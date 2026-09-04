"""
Custom training loop for detection model - avoids Keras multi-output complexities.
"""

import os
import json
import tensorflow as tf
import numpy as np

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

TFRECORD_PATH = os.path.join(BASE_DIR, 'data', 'coco', 'val_filtered.tfrecord')
LABEL_MAP_PATH = os.path.join(BASE_DIR, 'model', 'label_map.json')
EXPORTED_MODEL_DIR = os.path.join(BASE_DIR, 'model', 'saved_model_proper')
MODEL_INFO_PATH = os.path.join(BASE_DIR, 'model', 'model_info.json')

# Training params
NUM_CLASSES = 5
BATCH_SIZE = 8
NUM_EPOCHS = 10  # Very reduced for quick demo
LEARNING_RATE = 0.001
IMAGE_SIZE = (320, 320)
MAX_DETECTIONS = 20

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']
CLASS_WEIGHTS = [1.0, 5.0, 3.0, 6.0, 4.0]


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
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, boxes, labels


def to_targets(image, boxes, labels):
    num_boxes = tf.shape(boxes)[0]
    
    # Truncate or pad to MAX_DETECTIONS
    boxes_padded = boxes[:MAX_DETECTIONS]
    labels_padded = labels[:MAX_DETECTIONS]
    
    # Pad if fewer than MAX_DETECTIONS
    pad_amount = MAX_DETECTIONS - tf.shape(boxes_padded)[0]
    boxes_padded = tf.pad(boxes_padded, [[0, pad_amount], [0, 0]])
    labels_padded = tf.pad(labels_padded, [[0, pad_amount]], constant_values=-1)
    
    # Create one-hot: depth = NUM_CLASSES + 1 (for background/padding at index 0)
    # Valid labels are 0-4, padding is -1
    # Shift valid labels by +1 so: -1->0 (bg), 0->1 (person), 1->2 (bicycle), etc.
    labels_shifted = labels_padded + 1
    labels_onehot = tf.one_hot(labels_shifted, NUM_CLASSES + 1)[:, 1:]
    
    # Valid mask: 1 for real detections, 0 for padding
    valid = tf.cast(labels_padded >= 0, tf.float32)
    
    return image, (boxes_padded, labels_onehot, valid)


def create_dataset(tfrecord_path, batch_size, is_training=True):
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(to_targets, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.shuffle(2000)
        dataset = dataset.repeat()
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_model():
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
    
    x = Dense(1024, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(512, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.2)(x)
    
    # Output as dict
    boxes = Dense(MAX_DETECTIONS * 4, name='boxes')(x)
    boxes = Reshape((MAX_DETECTIONS, 4))(boxes)
    boxes = tf.keras.layers.Activation('sigmoid', name='boxes_out')(boxes)
    
    classes = Dense(MAX_DETECTIONS * NUM_CLASSES, name='classes')(x)
    classes = Reshape((MAX_DETECTIONS, NUM_CLASSES))(classes)
    classes = tf.keras.layers.Softmax(axis=-1, name='classes_out')(classes)
    
    confidence = Dense(MAX_DETECTIONS, activation='sigmoid', name='confidence_out')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs={
        'boxes': boxes,
        'classes': classes,
        'confidence': confidence
    })
    
    return model, backbone


def detection_loss(boxes_true, classes_true, valid, boxes_pred, classes_pred, confidence_pred):
    """Compute detection loss with valid mask."""
    valid = tf.cast(valid, tf.float32)
    valid_expanded = tf.expand_dims(valid, axis=-1)  # [batch, 20, 1]
    
    # Compute class weights per detection
    class_indices = tf.argmax(classes_true, axis=-1)  # [batch, 20]
    weight_values = tf.constant(CLASS_WEIGHTS, dtype=tf.float32)
    weights = tf.gather(weight_values, class_indices) * valid  # [batch, 20]
    
    # Box loss - simple L1 with valid mask
    box_diff = tf.abs(boxes_true - boxes_pred)  # [batch, 20, 4]
    box_loss = tf.reduce_sum(box_diff * valid_expanded) / (tf.reduce_sum(valid) * 4.0 + 1e-6)
    
    # Class loss - weighted categorical crossentropy per detection
    class_diff = tf.keras.losses.CategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)(classes_true, classes_pred)  # [batch, 20]
    class_diff = tf.expand_dims(class_diff, axis=-1)  # [batch, 20, 1]
    weights_expanded = tf.expand_dims(weights, axis=-1)  # [batch, 20, 1]
    class_loss = tf.reduce_sum(class_diff * weights_expanded) / (tf.reduce_sum(weights) + 1e-6)
    
    # Confidence loss
    conf_loss = tf.keras.losses.BinaryCrossentropy()(valid_expanded, confidence_pred)
    
    return box_loss + class_loss + conf_loss


def train_step(model, optimizer, images, boxes_true, classes_true, valid):
    """Single training step."""
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = detection_loss(
            boxes_true, classes_true, valid,
            predictions['boxes'], predictions['classes'], predictions['confidence']
        )
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss


def val_step(model, images, boxes_true, classes_true, valid):
    """Single validation step."""
    predictions = model(images, training=False)
    loss = detection_loss(
        boxes_true, classes_true, valid,
        predictions['boxes'], predictions['classes'], predictions['confidence']
    )
    return loss


def main():
    print("=" * 60)
    print("CUSTOM TRAINING LOOP FOR DETECTION MODEL")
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
    
    steps_per_epoch = 50  # Very reduced for quick demo
    total_steps = steps_per_epoch * NUM_EPOCHS
    
    # Phase 1: Train heads only
    print("\n" + "=" * 60)
    print("PHASE 1: Training heads (backbone frozen)")
    print("=" * 60)
    
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE, decay_steps=steps_per_epoch * (NUM_EPOCHS // 2), alpha=0.01)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    
    best_val_loss = float('inf')
    
    # Custom training loop
    for epoch in range(NUM_EPOCHS // 2):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS // 2}")
        
        # Training
        epoch_loss = 0
        for step, (images, targets) in enumerate(train_dataset):
            if step >= steps_per_epoch:
                break
            boxes_true, classes_true, valid = targets
            loss = train_step(model, optimizer, images, boxes_true, classes_true, valid)
            epoch_loss += loss.numpy()
            
            if step % 50 == 0:
                print(f"  Step {step}/{steps_per_epoch}, Loss: {loss:.4f}")
        
        avg_train_loss = epoch_loss / steps_per_epoch
        
        # Validation
        val_loss = 0
        val_steps = 30  # Reduced for speed
        for step, (images, targets) in enumerate(val_dataset):
            if step >= val_steps:
                break
            boxes_true, classes_true, valid = targets
            loss = val_step(model, images, boxes_true, classes_true, valid)
            val_loss += loss.numpy()
        
        avg_val_loss = val_loss / val_steps
        print(f"  Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_weights(os.path.join('../model', 'best_model.weights.h5'))
            print(f"  Saved best model (val_loss: {best_val_loss:.4f})")
    
    # Phase 2: Fine-tune backbone
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning backbone")
    print("=" * 60)
    
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    
    lr_schedule2 = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LEARNING_RATE / 10, decay_steps=steps_per_epoch * (NUM_EPOCHS // 2), alpha=0.01)
    optimizer2 = tf.keras.optimizers.Adam(learning_rate=lr_schedule2)
    
    for epoch in range(NUM_EPOCHS // 2, NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        
        epoch_loss = 0
        for step, (images, targets) in enumerate(train_dataset):
            if step >= steps_per_epoch:
                break
            boxes_true, classes_true, valid = targets
            loss = train_step(model, optimizer2, images, boxes_true, classes_true, valid)
            epoch_loss += loss.numpy()
            
            if step % 50 == 0:
                print(f"  Step {step}/{steps_per_epoch}, Loss: {loss:.4f}")
        
        avg_train_loss = epoch_loss / steps_per_epoch
        
        # Validation
        val_loss = 0
        val_steps = 30
        for step, (images, targets) in enumerate(val_dataset):
            if step >= val_steps:
                break
            boxes_true, classes_true, valid = targets
            loss = val_step(model, images, boxes_true, classes_true, valid)
            val_loss += loss.numpy()
        
        avg_val_loss = val_loss / val_steps
        print(f"  Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_weights(os.path.join('../model', 'best_model.weights.h5'))
            print(f"  Saved best model (val_loss: {best_val_loss:.4f})")
    
    # Load best weights and save final model
    print("\nLoading best weights and saving model...")
    model.load_weights(os.path.join('../model', 'best_model.weights.h5'))
    model.save(EXPORTED_MODEL_DIR + '.keras')
    tf.saved_model.save(model, EXPORTED_MODEL_DIR + '_serving')
    
    model_info = {
        'model_type': 'MobileNetV2 Dense Detection (Custom Training Loop)',
        'num_classes': NUM_CLASSES,
        'class_names': CLASS_NAMES,
        'input_size': list(IMAGE_SIZE),
        'max_detections': MAX_DETECTIONS,
        'confidence_threshold': 0.25,
        'training_epochs': NUM_EPOCHS,
        'class_weights': {i: w for i, w in enumerate(CLASS_WEIGHTS)},
        'backbone': 'MobileNetV2 (ImageNet pretrained)',
    }
    with open(MODEL_INFO_PATH, 'w') as f:
        json.dump(model_info, f, indent=2)
    
    print("Training complete!")


if __name__ == '__main__':
    main()