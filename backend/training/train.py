"""
Transfer learning script: Fine-tune SSD MobileNetV2 on filtered COCO dataset.
Uses TensorFlow Hub for the pretrained model.
"""

import os
import tensorflow as tf
import tensorflow_hub as hub
from object_detection.utils import config_util
from object_detection.builders import model_builder
from object_detection.utils import label_map_util
from object_detection.protos import pipeline_pb2
from google.protobuf import text_format

# Paths
PIPELINE_CONFIG_PATH = 'training/ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.config'
MODEL_DIR = 'training/checkpoints'
TFRECORD_PATH = 'data/coco/val_filtered.tfrecord'
LABEL_MAP_PATH = 'training/label_map.pbtxt'
EXPORTED_MODEL_DIR = '../model/saved_model'

# Training params
NUM_CLASSES = 5
BATCH_SIZE = 4
NUM_STEPS = 5000  # Adjust based on time budget
EVAL_STEPS = 500
CHECKPOINT_EVERY_N_STEPS = 1000

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']


def create_label_map():
    """Create label map file for the selected classes."""
    content = ''
    for i, name in enumerate(CLASS_NAMES):
        content += f"item {{\n  id: {i + 1}\n  name: '{name}'\n}}\n\n"
    
    with open(LABEL_MAP_PATH, 'w') as f:
        f.write(content)
    print(f"Label map saved to {LABEL_MAP_PATH}")


def download_base_model():
    """Download the pretrained SSD MobileNetV2 model from TF Hub."""
    # We'll use the TF Hub model handle for SSD MobileNetV2 FPNLite 320x320
    model_handle = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/fpnlite_320x320/1"
    print(f"Using model from TF Hub: {model_handle}")
    return model_handle


def create_pipeline_config(model_handle):
    """Create pipeline config for fine-tuning."""
    # Load base config from TF Hub model
    # We'll create a config programmatically since we don't have the .config file locally
    
    pipeline_config = pipeline_pb2.TrainEvalPipelineConfig()
    
    # Model config
    pipeline_config.model.ssd.num_classes = NUM_CLASSES
    pipeline_config.model.ssd.freeze_batchnorm = True
    
    # Use the feature extractor from TF Hub
    # Note: For TF Hub models, we typically use a different approach
    # Here we'll configure for a standard SSD MobileNetV2
    
    # Train config
    pipeline_config.train_config.batch_size = BATCH_SIZE
    pipeline_config.train_config.sync_replicas = False
    pipeline_config.train_config.startup_delay_steps = 0
    pipeline_config.train_config.replicas_to_aggregate = 1
    pipeline_config.train_config.num_steps = NUM_STEPS
    
    # Optimizer
    pipeline_config.train_config.optimizer.momentum_optimizer.learning_rate.cosine_decay_learning_rate.learning_rate_base = 0.001
    pipeline_config.train_config.optimizer.momentum_optimizer.learning_rate.cosine_decay_learning_rate.total_steps = NUM_STEPS
    pipeline_config.train_config.optimizer.momentum_optimizer.learning_rate.cosine_decay_learning_rate.warmup_learning_rate = 0.0001
    pipeline_config.train_config.optimizer.momentum_optimizer.learning_rate.cosine_decay_learning_rate.warmup_steps = 500
    pipeline_config.train_config.optimizer.momentum_optimizer.momentum_optimizer_value = 0.9
    
    # Fine-tuning checkpoint (we'll use the TF Hub model as init)
    pipeline_config.train_config.fine_tune_checkpoint = ""  # Will be set via TF Hub
    pipeline_config.train_config.fine_tune_checkpoint_type = "detection"
    pipeline_config.train_config.fine_tune_checkpoint_version = pipeline_pb2.TrainConfig.CheckpointVersion.V2
    
    # Data augmentation
    pipeline_config.train_config.data_augmentation_options.add().random_horizontal_flip
    pipeline_config.train_config.data_augmentation_options.add().random_vertical_flip
    pipeline_config.train_config.data_augmentation_options.add().random_rotation90
    pipeline_config.train_config.data_augmentation_options.add().random_crop_image
    pipeline_config.train_config.data_augmentation_options.add().random_adjust_brightness
    pipeline_config.train_config.data_augmentation_options.add().random_adjust_contrast
    
    # Train input reader
    pipeline_config.train_input_reader.label_map_path = LABEL_MAP_PATH
    pipeline_config.train_input_reader.tf_record_input_reader.input_path.append(TFRECORD_PATH)
    pipeline_config.train_input_reader.num_epochs = 10
    pipeline_config.train_input_reader.shuffle = True
    
    # Eval config
    pipeline_config.eval_config.num_examples = 100
    pipeline_config.eval_config.use_moving_averages = False
    pipeline_config.eval_config.batch_size = 1
    
    # Eval input reader
    pipeline_config.eval_input_reader[0].label_map_path = LABEL_MAP_PATH
    pipeline_config.eval_input_reader[0].tf_record_input_reader.input_path.append(TFRECORD_PATH)
    pipeline_config.eval_input_reader[0].shuffle = False
    pipeline_config.eval_input_reader[0].num_epochs = 1
    
    # Save config
    config_text = text_format.MessageToString(pipeline_config)
    with open(PIPELINE_CONFIG_PATH, 'w') as f:
        f.write(config_text)
    
    print(f"Pipeline config saved to {PIPELINE_CONFIG_PATH}")
    return pipeline_config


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
    
    # Labels are 0-indexed, but model expects 1-indexed (0 is background)
    labels = labels + 1
    
    return image, boxes, labels


def preprocess_fn(image, boxes, labels):
    """Preprocess image and boxes for training."""
    # Resize to 320x320
    image = tf.image.resize(image, (320, 320))
    
    # Boxes are already normalized, no need to adjust for resize
    # since they're in [0, 1] relative coordinates
    
    return image, boxes, labels


def create_input_fn(tfrecord_path, batch_size, is_training=True):
    """Create input function for training/eval."""
    dataset = tf.data.TFRecordDataset(tfrecord_path)
    dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
    
    if is_training:
        dataset = dataset.shuffle(1000)
        dataset = dataset.repeat()
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


def build_model():
    """Build the SSD MobileNetV2 model using TF Hub."""
    # Load the TF Hub model as a Keras layer
    model_handle = "https://tfhub.dev/tensorflow/ssd_mobilenet_v2/fpnlite_320x320/1"
    
    # Create a Keras model that wraps the TF Hub module
    inputs = tf.keras.Input(shape=(320, 320, 3), name='input_tensor')
    
    # Use the TF Hub model
    hub_layer = hub.KerasLayer(model_handle, trainable=True)
    outputs = hub_layer(inputs)
    
    # The TF Hub model returns a dict with detection_boxes, detection_scores, etc.
    # We need to adapt this for training
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


def main():
    """Main training function."""
    print("Starting transfer learning training...")
    
    # Create label map
    create_label_map()
    
    # Create pipeline config
    model_handle = download_base_model()
    create_pipeline_config(model_handle)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = create_input_fn(TFRECORD_PATH, BATCH_SIZE, is_training=True)
    eval_dataset = create_input_fn(TFRECORD_PATH, 1, is_training=False)
    
    # Build model
    print("Building model...")
    model = build_model()
    model.summary()
    
    # Compile model
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.001, momentum=0.9)
    
    # For object detection, we need custom loss
    # This is a simplified approach - in practice, you'd use the Object Detection API's model_builder
    model.compile(optimizer=optimizer)
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, 'ckpt-{epoch:04d}.weights.h5'),
            save_weights_only=True,
            save_freq=CHECKPOINT_EVERY_N_STEPS * BATCH_SIZE,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(MODEL_DIR, 'logs')),
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
    ]
    
    # Train
    print(f"Starting training for {NUM_STEPS} steps...")
    steps_per_epoch = 3016 // BATCH_SIZE  # num_train_images / batch_size
    epochs = NUM_STEPS // steps_per_epoch + 1
    
    history = model.fit(
        train_dataset,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        callbacks=callbacks,
        validation_data=eval_dataset,
        validation_steps=EVAL_STEPS,
        verbose=1
    )
    
    # Save the trained model
    print("Saving trained model...")
    model.save(EXPORTED_MODEL_DIR, save_format='tf')
    print(f"Model saved to {EXPORTED_MODEL_DIR}")
    
    print("Training complete!")


if __name__ == '__main__':
    main()