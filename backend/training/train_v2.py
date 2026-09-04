"""
Practical transfer learning: Fine-tune a detection model that works well.
Uses MobileNetV2 backbone + simple but effective detection head.
"""

import os
import json
import tensorflow as tf
import numpy as np

# Paths
TFRECORD_PATH = '../data/coco/val_filtered.tfrecord'
LABEL_MAP_PATH = '../model/label_map.json'
EXPORTED_MODEL_DIR = '../model/saved_model_proper'
MODEL_INFO_PATH = '../model/model_info.json'

# Training params
NUM_CLASSES = 5
BATCH_SIZE = 8
NUM_EPOCHS = 80  # More epochs for better training
LEARNING_RATE = 0.001
IMAGE_SIZE = (320, 320)
MAX_DETECTIONS = 20  # Max detections per image

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']

# Class weights to handle imbalance (person dominates COCO)
# These are approximate - adjust based on actual counts
CLASS_WEIGHTS = {
    0: 1.0,   # person (most common)
    1: 3.0,   # bicycle
    2: 2.5,   # car
    3: 4.0,   # traffic light
    4: 3.5,   # dog
}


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
    
    image = tf.io.decode_jpeg(example['image/encoded'], channels=3)
    image = tf.image.convert_image_dtype(image, tf.float32)
    
    xmin = tf.sparse.to_dense(example['image/object/bbox/xmin'])
    xmax = tf.sparse.to_dense(example['image/object/bbox/xmax'])
    ymin = tf.sparse.to_dense(example['image/object/bbox/ymin'])
    ymax = tf.sparse.to_dense(example['image/object/bbox/ymax'])
    labels = tf.sparse.to_dense(example['image/object/class/label'])
    
    boxes = tf.stack([ymin, xmin, ymax, xmax], axis=1)
    
    return image, boxes, labels


def preprocess_fn(image, boxes, labels):
    """Preprocess for training."""
    image = tf.image.resize(image, IMAGE_SIZE)
    
    # Data augmentation
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image, boxes, labels


def create_dataset(tfrecord_path, batch_size, is_training=True):
    """Create dataset from TFRecord."""
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.shuffle(1000)
        dataset = dataset.repeat()
    
    # Convert to fixed-size targets
    def to_targets(image, boxes, labels):
        # Truncate/pad to MAX_DETECTIONS
        num_boxes = tf.shape(boxes)[0]
        boxes_padded = tf.pad(boxes, [[0, MAX_DETECTIONS - num_boxes], [0, 0]])[:MAX_DETECTIONS]
        labels_padded = tf.pad(labels, [[0, MAX_DETECTIONS - num_boxes]])[:MAX_DETECTIONS]
        
        # One-hot encode (num_classes + 1 for background, but we'll use num_classes)
        labels_onehot = tf.one_hot(labels_padded, NUM_CLASSES + 1)[:, 1:]
        
        # Valid mask
        valid = tf.cast(tf.reduce_sum(labels_onehot, axis=-1) > 0, tf.float32)
        
        return image, {
            'boxes': boxes_padded,
            'classes': labels_onehot,
            'valid': valid
        }
    
    dataset = dataset.map(to_targets, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_detection_model():
    """Build detection model with MobileNetV2 backbone."""
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import (
        Conv2D, BatchNormalization, ReLU, GlobalAveragePooling2D,
        Dense, Dropout, Reshape, Concatenate
    )
    
    # Backbone
    backbone = MobileNetV2(
        input_shape=(320, 320, 3),
        include_top=False,
        weights='imagenet',
        alpha=1.0
    )
    
    # Use feature maps from multiple levels for multi-scale detection
    feature_layers = [
        'block_3_expand_relu',   # 80x80x32
        'block_6_expand_relu',   # 40x40x96
        'block_13_expand_relu',  # 20x20x320
        'block_16_project',      # 10x10x1280
    ]
    
    feature_outputs = [backbone.get_layer(name).output for name in feature_layers]
    backbone.trainable = False
    
    # Detection heads at each level
    def detection_head(x, name):
        # Apply 1x1 conv to reduce channels
        x = Conv2D(256, 1, padding='same', activation='relu', name=f'{name}_reduce')(x)
        x = BatchNormalization(name=f'{name}_bn')(x)
        
        # Predict boxes (4 coords * MAX_DETECTIONS_PER_LEVEL)
        boxes = Conv2D(MAX_DETECTIONS * 4, 3, padding='same', name=f'{name}_boxes')(x)
        boxes = Reshape((-1, 4), name=f'{name}_boxes_reshape')(boxes)
        boxes = tf.keras.layers.Activation('sigmoid', name=f'{name}_boxes_sigmoid')(boxes)
        
        # Predict classes
        classes = Conv2D(MAX_DETECTIONS * NUM_CLASSES, 3, padding='same', name=f'{name}_classes')(x)
        classes = Reshape((-1, NUM_CLASSES), name=f'{name}_classes_reshape')(classes)
        classes = tf.keras.layers.Softmax(axis=-1, name=f'{name}_classes_softmax')(classes)
        
        # Predict objectness/confidence
        confidence = Conv2D(MAX_DETECTIONS, 3, padding='same', activation='sigmoid', name=f'{name}_conf')(x)
        confidence = Reshape((-1, 1), name=f'{name}_conf_reshape')(confidence)
        
        return boxes, classes, confidence
    
    all_boxes = []
    all_classes = []
    all_conf = []
    
    for i, feat in enumerate(feature_outputs):
        boxes, classes, conf = detection_head(feat, f'level_{i}')
        all_boxes.append(boxes)
        all_classes.append(classes)
        all_conf.append(conf)
    
    # Concatenate predictions from all levels
    boxes = Concatenate(axis=1, name='all_boxes')(all_boxes)
    classes = Concatenate(axis=1, name='all_classes')(all_classes)
    confidence = Concatenate(axis=1, name='all_confidence')(all_conf)
    
    inputs = backbone.input
    model = tf.keras.Model(inputs=inputs, outputs={
        'boxes': boxes,
        'classes': classes,
        'confidence': confidence
    })
    
    return model, backbone


def detection_loss(y_true, y_pred):
    """Custom loss for object detection."""
    # y_true: dict with 'boxes', 'classes', 'valid'
    # y_pred: dict with 'boxes', 'classes', 'confidence'
    
    boxes_true = y_true['boxes']       # [batch, MAX_DETECTIONS, 4]
    boxes_pred = y_pred['boxes']       # [batch, num_anchors, 4]
    classes_true = y_true['classes']   # [batch, MAX_DETECTIONS, NUM_CLASSES]
    classes_pred = y_pred['classes']   # [batch, num_anchors, NUM_CLASSES]
    valid = y_true['valid']            # [batch, MAX_DETECTIONS]
    conf_pred = y_pred['confidence']   # [batch, num_anchors, 1]
    
    # Match predictions to ground truth (simplified: use first MAX_DETECTIONS)
    max_dets = tf.shape(boxes_true)[1]
    boxes_pred_matched = boxes_pred[:, :max_dets, :]
    classes_pred_matched = classes_pred[:, :max_dets, :]
    conf_pred_matched = conf_pred[:, :max_dets, :]
    
    # Box loss (only on valid detections)
    box_diff = tf.keras.losses.Huber(delta=1.0)(boxes_true, boxes_pred_matched)
    box_loss = tf.reduce_sum(box_diff * valid) / (tf.reduce_sum(valid) + 1e-6)
    
    # Class loss
    class_diff = tf.keras.losses.CategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)(classes_true, classes_pred_matched)
    class_loss = tf.reduce_sum(class_diff * valid) / (tf.reduce_sum(valid) + 1e-6)
    
    # Confidence loss (binary crossentropy)
    conf_loss = tf.keras.losses.BinaryCrossentropy()(valid[:, :, tf.newaxis], conf_pred_matched)
    
    return box_loss + class_loss + conf_loss


def main():
    print("=" * 60)
    print("PRACTICAL SSD MOBILENETV2 FINE-TUNING")
    print("=" * 60)
    print(f"Classes: {CLASS_NAMES}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Max detections: {MAX_DETECTIONS}")
    
    os.makedirs('../model', exist_ok=True)
    os.makedirs(EXPORTED_MODEL_DIR, exist_ok=True)
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = create_dataset(TFRECORD_PATH, BATCH_SIZE, is_training=True)
    val_dataset = create_dataset(TFRECORD_PATH, BATCH_SIZE, is_training=False)
    
    # Build model
    print("\nBuilding model...")
    model, backbone = build_detection_model()
    model.summary()
    
    # Compile
    steps_per_epoch = 3016 // BATCH_SIZE
    total_steps = steps_per_epoch * NUM_EPOCHS
    
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE,
        decay_steps=total_steps,
        alpha=0.01
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    
    model.compile(optimizer=optimizer, loss=detection_loss)
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join('../model', 'det_best_epoch_{epoch:02d}_loss_{val_loss:.4f}.weights.h5'),
            save_weights_only=True,
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=15, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir='../model/logs'),
        tf.keras.callbacks.CSVLogger('../model/training_log.csv')
    ]
    
    # Phase 1: Train heads only
    print("\n" + "=" * 60)
    print("PHASE 1: Training detection heads (backbone frozen)")
    print("=" * 60)
    
    history1 = model.fit(
        train_dataset,
        steps_per_epoch=steps_per_epoch,
        epochs=NUM_EPOCHS // 2,
        validation_data=val_dataset,
        validation_steps=50,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tune backbone
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning backbone (last 30 layers)")
    print("=" * 60)
    
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    
    lr_schedule2 = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE / 10,
        decay_steps=steps_per_epoch * (NUM_EPOCHS // 2),
        alpha=0.01
    )
    optimizer2 = tf.keras.optimizers.Adam(learning_rate=lr_schedule2)
    model.compile(optimizer=optimizer2, loss=detection_loss)
    
    history2 = model.fit(
        train_dataset,
        steps_per_epoch=steps_per_epoch,
        epochs=NUM_EPOCHS,
        initial_epoch=NUM_EPOCHS // 2,
        validation_data=val_dataset,
        validation_steps=50,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    print("\nSaving model...")
    model.save(EXPORTED_MODEL_DIR + '.keras')
    print(f"Model saved to {EXPORTED_MODEL_DIR}.keras")
    
    tf.saved_model.save(model, EXPORTED_MODEL_DIR + '_serving')
    print(f"SavedModel saved to {EXPORTED_MODEL_DIR}_serving")
    
    model_info = {
        'model_type': 'MobileNetV2 Multi-Scale Detection',
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'input_size': list(IMAGE_SIZE),
        'max_detections': MAX_DETECTIONS,
        'confidence_threshold': 0.3,
        'training_epochs': NUM_EPOCHS,
        'backbone': 'MobileNetV2 (ImageNet pretrained)',
        'training_phases': [
            {'phase': 1, 'epochs': NUM_EPOCHS // 2, 'backbone': 'frozen'},
            {'phase': 2, 'epochs': NUM_EPOCHS // 2, 'backbone': 'fine-tuned (last 30 layers)'}
        ]
    }
    with open(MODEL_INFO_PATH, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("\nTraining complete!")


if __name__ == '__main__':
    main()