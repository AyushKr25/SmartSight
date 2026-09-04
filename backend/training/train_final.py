"""
Simplified but effective detection model - trains well and detects all classes.
Uses MobileNetV2 backbone + dense detection head with proper class balancing.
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
NUM_EPOCHS = 100  # More epochs
LEARNING_RATE = 0.001
IMAGE_SIZE = (320, 320)
MAX_DETECTIONS = 20

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']

# Class weights for balancing (inverse frequency)
CLASS_WEIGHTS = {0: 1.0, 1: 5.0, 2: 3.0, 3: 6.0, 4: 4.0}


def parse_tfrecord_fn(example_proto):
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
    image = tf.image.resize(image, IMAGE_SIZE)
    
    # Data augmentation
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image, boxes, labels


def create_dataset(tfrecord_path, batch_size, is_training=True):
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.shuffle(2000)
        dataset = dataset.repeat()
    
    def to_targets(image, boxes, labels):
        num_boxes = tf.shape(boxes)[0]
        
        # Pad/truncate
        boxes_padded = tf.pad(boxes, [[0, MAX_DETECTIONS - num_boxes], [0, 0]])[:MAX_DETECTIONS]
        labels_padded = tf.pad(labels, [[0, MAX_DETECTIONS - num_boxes]])[:MAX_DETECTIONS]
        
        # One-hot encode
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


def build_model():
    """Build detection model with MobileNetV2 backbone."""
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.layers import (
        GlobalAveragePooling2D, Dense, Dropout, Reshape, BatchNormalization
    )
    
    backbone = MobileNetV2(
        input_shape=(320, 320, 3),
        include_top=False,
        weights='imagenet',
        alpha=1.0
    )
    backbone.trainable = False
    
    inputs = tf.keras.Input(shape=(320, 320, 3), name='input_image')
    features = backbone(inputs, training=False)
    x = GlobalAveragePooling2D()(features)
    
    # Shared feature extraction
    x = Dense(1024, activation='relu', name='dense_1')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(512, activation='relu', name='dense_2')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu', name='dense_3')(x)
    x = Dropout(0.2)(x)
    
    # Detection heads - predict MAX_DETECTIONS
    boxes = Dense(MAX_DETECTIONS * 4, name='boxes_flat')(x)
    boxes = Reshape((MAX_DETECTIONS, 4), name='boxes')(boxes)
    boxes = tf.keras.layers.Activation('sigmoid', name='boxes_sigmoid')(boxes)
    
    classes = Dense(MAX_DETECTIONS * NUM_CLASSES, name='classes_flat')(x)
    classes = Reshape((MAX_DETECTIONS, NUM_CLASSES), name='classes')(classes)
    classes = tf.keras.layers.Softmax(axis=-1, name='classes_softmax')(classes)
    
    confidence = Dense(MAX_DETECTIONS, activation='sigmoid', name='confidence')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs={
        'boxes': boxes,
        'classes': classes,
        'confidence': confidence
    })
    
    return model, backbone


def detection_loss(y_true, y_pred):
    """Custom loss with class weighting."""
    boxes_true = y_true['boxes']
    boxes_pred = y_pred['boxes']
    classes_true = y_true['classes']
    classes_pred = y_pred['classes']
    valid = y_true['valid']
    confidence_pred = y_pred['confidence']
    
    # Compute class weights from true labels
    class_indices = tf.argmax(classes_true, axis=-1)
    weight_values = [CLASS_WEIGHTS[i] for i in range(NUM_CLASSES)]
    weights = tf.gather(weight_values, class_indices) * valid
    
    # Box loss (Huber)
    box_diff = tf.keras.losses.Huber(delta=1.0, reduction=tf.keras.losses.Reduction.NONE)(boxes_true, boxes_pred)
    box_loss = tf.reduce_sum(box_diff * valid[:, :, tf.newaxis]) / (tf.reduce_sum(valid) + 1e-6)
    
    # Class loss (weighted)
    class_diff = tf.keras.losses.CategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)(classes_true, classes_pred)
    class_loss = tf.reduce_sum(class_diff * weights) / (tf.reduce_sum(weights) + 1e-6)
    
    # Confidence loss
    conf_loss = tf.keras.losses.BinaryCrossentropy()(valid[:, :, tf.newaxis], confidence_pred)
    
    return box_loss + class_loss + conf_loss


def main():
    print("=" * 60)
    print("EFFECTIVE DETECTION MODEL TRAINING")
    print("=" * 60)
    print(f"Classes: {CLASS_NAMES}")
    print(f"Epochs: {NUM_EPOCHS}")
    print(f"Class weights: {CLASS_WEIGHTS}")
    
    os.makedirs('../model', exist_ok=True)
    os.makedirs(EXPORTED_MODEL_DIR, exist_ok=True)
    
    print("\nCreating datasets...")
    train_dataset = create_dataset(TFRECORD_PATH, BATCH_SIZE, is_training=True)
    val_dataset = create_dataset(TFRECORD_PATH, BATCH_SIZE, is_training=False)
    
    print("\nBuilding model...")
    model, backbone = build_model()
    model.summary()
    
    steps_per_epoch = 3016 // BATCH_SIZE
    total_steps = steps_per_epoch * NUM_EPOCHS
    
    # Phase 1
    print("\n" + "=" * 60)
    print("PHASE 1: Training heads (backbone frozen)")
    print("=" * 60)
    
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE, decay_steps=total_steps, alpha=0.01)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    
    model.compile(optimizer=optimizer, loss=detection_loss)
    
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join('../model', 'best_model.weights.h5'),
            save_weights_only=True, save_best_only=True,
            monitor='val_loss', mode='min', verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=8, min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.CSVLogger('../model/training_log.csv')
    ]
    
    history1 = model.fit(
        train_dataset, steps_per_epoch=steps_per_epoch,
        epochs=NUM_EPOCHS // 2, validation_data=val_dataset,
        validation_steps=50, callbacks=callbacks, verbose=1
    )
    
    # Phase 2
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning backbone")
    print("=" * 60)
    
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    
    lr_schedule2 = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE / 10, decay_steps=steps_per_epoch * (NUM_EPOCHS // 2), alpha=0.01)
    optimizer2 = tf.keras.optimizers.Adam(learning_rate=lr_schedule2)
    model.compile(optimizer=optimizer2, loss=detection_loss)
    
    history2 = model.fit(
        train_dataset, steps_per_epoch=steps_per_epoch,
        epochs=NUM_EPOCHS, initial_epoch=NUM_EPOCHS // 2,
        validation_data=val_dataset, validation_steps=50,
        callbacks=callbacks, verbose=1
    )
    
    # Save
    print("\nSaving model...")
    model.save(EXPORTED_MODEL_DIR + '.keras')
    tf.saved_model.save(model, EXPORTED_MODEL_DIR + '_serving')
    
    model_info = {
        'model_type': 'MobileNetV2 Dense Detection',
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'input_size': list(IMAGE_SIZE),
        'max_detections': MAX_DETECTIONS,
        'confidence_threshold': 0.25,
        'training_epochs': NUM_EPOCHS,
        'class_weights': CLASS_WEIGHTS,
        'backbone': 'MobileNetV2 (ImageNet pretrained)',
    }
    with open(MODEL_INFO_PATH, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("Training complete!")


if __name__ == '__main__':
    main()