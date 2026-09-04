"""
Evaluate the trained model on validation set and export for deployment.
"""

import os
import json
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # backend/

# Paths
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'saved_model.keras')
LABEL_MAP_PATH = os.path.join(BASE_DIR, 'model', 'label_map.json')
TFRECORD_PATH = os.path.join(BASE_DIR, 'data', 'coco', 'val_filtered.tfrecord')
OUTPUT_DIR = os.path.join(BASE_DIR, 'model', 'eval_results')
EXPORT_PATH = os.path.join(BASE_DIR, 'model', 'saved_model_serving')
MODEL_INFO_PATH = os.path.join(BASE_DIR, 'model', 'model_info.json')

# Parameters
NUM_CLASSES = 5
BATCH_SIZE = 4
IMAGE_SIZE = (320, 320)
CONFIDENCE_THRESHOLD = 0.3

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']


def load_model():
    """Load the trained model."""
    print(f"Loading model from {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"Model loaded successfully")
    return model


def load_label_map():
    """Load label map."""
    print(f"Loading label map from {LABEL_MAP_PATH}")
    with open(LABEL_MAP_PATH, 'r') as f:
        label_map = json.load(f)
    # Convert keys to int
    label_map = {int(k): v for k, v in label_map.items()}
    return label_map


def parse_tfrecord_fn(example_proto):
    """Parse a single TFRecord example."""
    feature_description = {
        'image/height': tf.io.FixedLenFeature([], tf.int64),
        'image/width': tf.io.FixedLenFeature([], tf.int64),
        'image/filename': tf.io.FixedLenFeature([], tf.string),
        'image/source_id': tf.io.FixedLenFeature([], tf.string),
        'image/encoded': tf.io.FixedLenFeature([], tf.string),
        'image/format': tf.io.FixedLenFeature([], tf.string),
        'image/object/bbox/xmin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/xmax': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymin': tf.io.VarLenFeature(tf.float32),
        'image/object/bbox/ymax': tf.io.VarLenFeature(tf.float32),
        'image/object/class/label': tf.io.VarLenFeature(tf.int64),
        'image/object/class/text': tf.io.VarLenFeature(tf.string),
    }
    example = tf.io.parse_single_example(example_proto, feature_description)
    
    # Parse image
    image = tf.io.decode_jpeg(example['image/encoded'], channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    
    # Parse bounding boxes
    xmin = tf.sparse.to_dense(example['image/object/bbox/xmin'])
    xmax = tf.sparse.to_dense(example['image/object/bbox/xmax'])
    ymin = tf.sparse.to_dense(example['image/object/bbox/ymin'])
    ymax = tf.sparse.to_dense(example['image/object/bbox/ymax'])
    labels = tf.sparse.to_dense(example['image/object/class/label'])
    
    # Stack boxes: [num_boxes, 4] in [ymin, xmin, ymax, xmax] format
    boxes = tf.stack([ymin, xmin, ymax, xmax], axis=1)
    
    return image, boxes, labels, example['image/filename']


def preprocess_fn(image, boxes, labels, filename):
    """Preprocess image for evaluation."""
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, boxes, labels, filename


def create_eval_dataset(tfrecord_path, batch_size):
    """Create evaluation dataset."""
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.padded_batch(batch_size, padded_shapes=(
        (320, 320, 3),
        (None, 4),
        (None,),
        ()
    ))
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def postprocess_predictions(predictions, confidence_threshold=0.3):
    """Convert model outputs to detection results."""
    # predictions from model.predict are already numpy arrays
    boxes = predictions['boxes']  # [batch, 10, 4]
    classes = predictions['classes']  # [batch, 10, 5]
    confidence = predictions['confidence']  # [batch, 10]
    
    results = []
    for b in range(boxes.shape[0]):
        img_results = []
        for d in range(boxes.shape[1]):
            if confidence[b, d] >= confidence_threshold:
                class_idx = np.argmax(classes[b, d])
                class_score = classes[b, d, class_idx]
                if class_score > 0:
                    img_results.append({
                        'bbox': boxes[b, d].tolist(),  # [ymin, xmin, ymax, xmax]
                        'class_id': int(class_idx),
                        'class_name': CLASS_NAMES[class_idx],
                        'confidence': float(confidence[b, d] * class_score)
                    })
        results.append(img_results)
    return results


def draw_boxes(image, detections, label_map):
    """Draw bounding boxes on image."""
    img = image.copy()
    h, w = img.shape[:2]
    
    for det in detections:
        ymin, xmin, ymax, xmax = det['bbox']
        # Convert normalized to pixel coordinates
        x1, y1 = int(xmin * w), int(ymin * h)
        x2, y2 = int(xmax * w), int(ymax * h)
        
        # Draw box
        color = (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        if 'confidence' in det:
            label = f"{det['class_name']}: {det['confidence']:.2f}"
        else:
            label = det['class_name']
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return img


def evaluate_model(model, dataset, label_map, max_batches=20):
    """Evaluate model and save visualizations."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_predictions = []
    all_ground_truth = []
    
    for batch_idx, (images, boxes, labels, filenames) in enumerate(dataset.take(max_batches)):
        # Run inference
        predictions = model.predict(images, verbose=0)
        detections = postprocess_predictions(predictions, CONFIDENCE_THRESHOLD)
        
        # Convert ground truth
        for b in range(images.shape[0]):
            img_detections = detections[b]
            
            # Ground truth for this image
            gt_boxes = boxes[b].numpy()
            gt_labels = labels[b].numpy()
            
            gt_results = []
            for i in range(len(gt_labels)):
                if gt_labels[i] >= 0:  # Valid label
                    gt_results.append({
                        'bbox': gt_boxes[i].tolist(),
                        'class_id': int(gt_labels[i]),
                        'class_name': CLASS_NAMES[gt_labels[i]]
                    })
            
            # Convert image back to uint8 for visualization
            img = (images[b].numpy() * 255).astype(np.uint8)
            
            # Draw predictions
            img_pred = draw_boxes(img, img_detections, label_map)
            
            # Draw ground truth
            img_gt = draw_boxes(img, gt_results, label_map)
            
            # Save side by side
            combined = np.hstack([img_gt, img_pred])
            filename = filenames[b].numpy().decode('utf-8')
            output_path = os.path.join(OUTPUT_DIR, f"eval_{batch_idx}_{b}_{filename}")
            cv2.imwrite(output_path, cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
            
            all_predictions.append(img_detections)
            all_ground_truth.append(gt_results)
            
            if batch_idx * BATCH_SIZE + b < 10:
                print(f"Image {filename}: {len(img_detections)} predictions, {len(gt_results)} ground truth")
    
    print(f"Evaluation complete. Results saved to {OUTPUT_DIR}")
    return all_predictions, all_ground_truth


def compute_iou(box1, box2):
    """Compute IoU between two boxes [ymin, xmin, ymax, xmax]."""
    y1_min, x1_min, y1_max, x1_max = box1
    y2_min, x2_min, y2_max, x2_max = box2
    
    # Intersection
    inter_ymin = max(y1_min, y2_min)
    inter_xmin = max(x1_min, x2_min)
    inter_ymax = min(y1_max, y2_max)
    inter_xmax = min(x1_max, x2_max)
    
    if inter_ymax <= inter_ymin or inter_xmax <= inter_xmin:
        return 0.0
    
    inter_area = (inter_ymax - inter_ymin) * (inter_xmax - inter_xmin)
    box1_area = (y1_max - y1_min) * (x1_max - x1_min)
    box2_area = (y2_max - y2_min) * (x2_max - x2_min)
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def compute_ap(predictions, ground_truth, iou_threshold=0.5):
    """Compute Average Precision (simplified)."""
    # This is a simplified AP calculation
    # For each class, match predictions to ground truth
    aps = []
    
    for class_id in range(NUM_CLASSES):
        # Collect all predictions for this class
        class_preds = []
        for img_idx, preds in enumerate(predictions):
            for pred in preds:
                if pred['class_id'] == class_id:
                    class_preds.append({
                        'image_idx': img_idx,
                        'bbox': pred['bbox'],
                        'confidence': pred['confidence']
                    })
        
        # Sort by confidence
        class_preds.sort(key=lambda x: x['confidence'], reverse=True)
        
        # Collect ground truth for this class
        class_gt = []
        for img_idx, gts in enumerate(ground_truth):
            for gt in gts:
                if gt['class_id'] == class_id:
                    class_gt.append({
                        'image_idx': img_idx,
                        'bbox': gt['bbox'],
                        'matched': False
                    })
        
        if len(class_gt) == 0:
            continue
        
        # Match predictions to ground truth
        tp = 0
        fp = 0
        for pred in class_preds:
            best_iou = 0
            best_gt_idx = -1
            for gt_idx, gt in enumerate(class_gt):
                if gt['image_idx'] == pred['image_idx'] and not gt['matched']:
                    iou = compute_iou(pred['bbox'], gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
            
            if best_iou >= iou_threshold:
                tp += 1
                class_gt[best_gt_idx]['matched'] = True
            else:
                fp += 1
        
        # Compute precision/recall
        if tp + fp > 0:
            precision = tp / (tp + fp)
            recall = tp / len(class_gt)
            ap = precision * recall  # Simplified
            aps.append(ap)
            print(f"  {CLASS_NAMES[class_id]}: P={precision:.3f}, R={recall:.3f}, AP={ap:.3f}")
    
    if aps:
        map_score = np.mean(aps)
        print(f"mAP@0.5: {map_score:.3f}")
        return map_score
    return 0.0


def export_saved_model(model, export_path):
    """Export model in TensorFlow SavedModel format for serving."""
    # Save as SavedModel (TF serving format)
    tf.saved_model.save(model, export_path)
    print(f"SavedModel exported to {export_path}")


def main():
    """Main evaluation and export function."""
    print("Starting model evaluation and export...")
    
    # Load model and label map
    model = load_model()
    label_map = load_label_map()
    
    # Create evaluation dataset
    print("Creating evaluation dataset...")
    eval_dataset = create_eval_dataset(TFRECORD_PATH, BATCH_SIZE)
    
    # Evaluate
    print("Running evaluation...")
    predictions, ground_truth = evaluate_model(model, eval_dataset, label_map, max_batches=10)
    
    # Compute mAP
    print("\nComputing mAP...")
    map_score = compute_ap(predictions, ground_truth)
    
    # Export SavedModel for serving
    print("\nExporting SavedModel for serving...")
    export_saved_model(model, EXPORT_PATH)
    
    # Also save a lightweight version info
    model_info = {
        'model_type': 'MobileNetV2 Detection',
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'input_size': list(IMAGE_SIZE),
        'confidence_threshold': CONFIDENCE_THRESHOLD,
        'mAP': float(map_score)
    }
    with open(MODEL_INFO_PATH, 'w') as f:
        json.dump(model_info, f, indent=2)
    print(f"Model info saved to {MODEL_INFO_PATH}")
    
    print("\nEvaluation and export complete!")


if __name__ == '__main__':
    main()