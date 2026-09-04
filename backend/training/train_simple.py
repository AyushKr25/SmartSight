"""
Simplified transfer learning using Keras MobileNetV2 backbone.
Fine-tunes a detection head on top of pretrained MobileNetV2.
"""

import os
import tensorflow as tf
import numpy as np
import json

# Paths
TFRECORD_PATH = 'data/coco/val_filtered.tfrecord'
LABEL_MAP_PATH = 'training/label_map.json'
EXPORTED_MODEL_DIR = '../model/saved_model'

# Training params
NUM_CLASSES = 5
BATCH_SIZE = 4
NUM_STEPS = 200  # Very reduced for quick demo
LEARNING_RATE = 0.001
IMAGE_SIZE = (320, 320)

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']


def create_label_map():
    """Create label map as JSON."""
    label_map = {i: name for i, name in enumerate(CLASS_NAMES)}
    with open(LABEL_MAP_PATH, 'w') as f:
        json.dump(label_map, f)
    print(f"Label map saved to {LABEL_MAP_PATH}")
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
    
    return image, boxes, labels


def preprocess_fn(image, boxes, labels):
    """Preprocess image and boxes for training."""
    # Resize to 320x320
    image = tf.image.resize(image, IMAGE_SIZE)
    
    # Boxes are already normalized [0,1], no adjustment needed for resize
    
    return image, boxes, labels


def create_dataset(tfrecord_path, batch_size, is_training=True):
    """Create dataset from TFRecord."""
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.shuffle(1000)
        dataset = dataset.repeat()
    
    dataset = dataset.padded_batch(batch_size, padded_shapes=(
        (320, 320, 3),  # image
        (None, 4),      # boxes (variable number per image)
        (None,)         # labels (variable number per image)
    ))
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def build_detection_model():
    """Build a detection model using Keras MobileNetV2 backbone."""
    # Use Keras MobileNetV2 as backbone (pretrained on ImageNet)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(320, 320, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze backbone initially
    backbone.trainable = False
    
    # Input
    inputs = tf.keras.Input(shape=(320, 320, 3), name='input_image')
    
    # Backbone
    features = backbone(inputs, training=False)
    
    # Global average pooling to get feature vector
    x = tf.keras.layers.GlobalAveragePooling2D()(features)
    
    # Detection head - predict fixed number of detections
    x = tf.keras.layers.Dense(512, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    
    # Output heads - predict max 10 detections per image
    max_detections = 10
    boxes_output = tf.keras.layers.Dense(max_detections * 4, activation='sigmoid', name='boxes')(x)
    boxes_output = tf.keras.layers.Reshape((max_detections, 4))(boxes_output)
    
    classes_output = tf.keras.layers.Dense(max_detections * NUM_CLASSES, name='class_logits')(x)
    classes_output = tf.keras.layers.Reshape((max_detections, NUM_CLASSES))(classes_output)
    classes_output = tf.keras.layers.Softmax(axis=-1)(classes_output)
    
    # Confidence scores
    confidence_output = tf.keras.layers.Dense(max_detections, activation='sigmoid', name='confidence')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs={
        'boxes': boxes_output,
        'classes': classes_output,
        'confidence': confidence_output
    })
    
    return model, backbone


def detection_loss(y_true, y_pred):
    """Custom loss for object detection."""
    boxes_true = y_true['boxes']
    boxes_pred = y_pred['boxes']
    classes_true = y_true['classes']
    classes_pred = y_pred['classes']
    confidence_true = y_true['confidence']
    confidence_pred = y_pred['confidence']
    
    # Box loss (Huber/smooth L1)
    box_loss = tf.keras.losses.Huber()(boxes_true, boxes_pred)
    
    # Class loss (categorical crossentropy)
    class_loss = tf.keras.losses.CategoricalCrossentropy()(classes_true, classes_pred)
    
    # Confidence loss (binary crossentropy)
    conf_loss = tf.keras.losses.BinaryCrossentropy()(confidence_true, confidence_pred)
    
    total_loss = box_loss + class_loss + conf_loss
    return total_loss


def prepare_targets(boxes, labels, max_detections=10):
    """Convert ground truth boxes/labels to fixed-size targets."""
    batch_size = tf.shape(boxes)[0]
    
    # Truncate if more than max_detections, pad if fewer
    num_detections = tf.shape(boxes)[1]
    
    # Truncate boxes and labels to max_detections
    boxes_truncated = boxes[:, :max_detections, :]
    labels_truncated = labels[:, :max_detections]
    
    # Pad if fewer than max_detections
    pad_amount = max_detections - tf.shape(boxes_truncated)[1]
    boxes_padded = tf.pad(boxes_truncated, [[0, 0], [0, pad_amount], [0, 0]])
    labels_padded = tf.pad(labels_truncated, [[0, 0], [0, pad_amount]])
    
    # One-hot encode labels
    labels_onehot = tf.one_hot(labels_padded, NUM_CLASSES)
    
    # Confidence: 1 for real detections, 0 for padding
    confidence = tf.cast(tf.reduce_sum(labels_onehot, axis=-1) > 0, tf.float32)
    
    return {
        'boxes': boxes_padded,
        'classes': labels_onehot,
        'confidence': confidence
    }


def train_step(model, optimizer, images, boxes, labels):
    """Single training step."""
    targets = prepare_targets(boxes, labels)
    
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = detection_loss(targets, predictions)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    
    return loss


def evaluate(model, dataset, num_batches=10):
    """Evaluate model on validation set."""
    total_loss = 0
    count = 0
    
    for images, boxes, labels in dataset.take(num_batches):
        targets = prepare_targets(boxes, labels)
        predictions = model(images, training=False)
        loss = detection_loss(targets, predictions)
        total_loss += loss
        count += 1
    
    return total_loss / count if count > 0 else 0


def main():
    """Main training function."""
    print("Starting simplified transfer learning training...")
    print(f"Num classes: {NUM_CLASSES}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Num steps: {NUM_STEPS}")
    
    # Create label map
    create_label_map()
    
    # Create directories
    os.makedirs('../model', exist_ok=True)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = create_dataset(TFRECORD_PATH, BATCH_SIZE, is_training=True)
    eval_dataset = create_dataset(TFRECORD_PATH, BATCH_SIZE, is_training=False)
    
    # Build model
    print("Building model...")
    model, backbone = build_detection_model()
    model.summary()
    
    # Optimizer
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    
    # Training loop
    print(f"Starting training for {NUM_STEPS} steps...")
    step = 0
    best_eval_loss = float('inf')
    
    for images, boxes, labels in train_dataset:
        if step >= NUM_STEPS:
            break
        
        loss = train_step(model, optimizer, images, boxes, labels)
        
        if step % 100 == 0:
            print(f"Step {step}, Loss: {loss:.4f}")
        
        if step % 50 == 0 and step > 0:
            eval_loss = evaluate(model, eval_dataset)
            print(f"Step {step}, Eval Loss: {eval_loss:.4f}")
            
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                # Save best model
                model.save_weights(os.path.join('../model', 'best_model.weights.h5'))
                print(f"  Saved best model (eval_loss: {eval_loss:.4f})")
        
        step += 1
    
    # Unfreeze backbone for fine-tuning (last few layers)
    print("Fine-tuning backbone...")
    backbone.trainable = True
    # Freeze early layers, only train last 20 layers
    for layer in backbone.layers[:-20]:
        layer.trainable = False
    
    # Continue training with lower learning rate
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10)
    
    for images, boxes, labels in train_dataset:
        if step >= NUM_STEPS + 50:
            break
        
        loss = train_step(model, optimizer, images, boxes, labels)
        
        if step % 50 == 0:
            print(f"Fine-tune Step {step}, Loss: {loss:.4f}")
        
        step += 1
    
    # Final evaluation
    eval_loss = evaluate(model, eval_dataset)
    print(f"Final Eval Loss: {eval_loss:.4f}")
    
    # Save final model
    print("Saving final model...")
    model.save(EXPORTED_MODEL_DIR + '.keras')
    print(f"Model saved to {EXPORTED_MODEL_DIR}.keras")
    
    # Also save as TFLite for deployment
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    tflite_path = os.path.join('../model', 'model.tflite')
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)
    print(f"TFLite model saved to {tflite_path}")
    
    print("Training complete!")


if __name__ == '__main__':
    main()