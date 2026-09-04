import os
import tensorflow as tf

# Enable eager execution for debugging
tf.config.run_functions_eagerly(True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)

TFRECORD_PATH = os.path.join(BASE_DIR, 'data', 'coco', 'val_filtered.tfrecord')
BATCH_SIZE = 8
IMAGE_SIZE = (320, 320)
MAX_DETECTIONS = 20
NUM_CLASSES = 5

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

# Test with raw dataset first
dataset = tf.data.TFRecordDataset(TFRECORD_PATH)
dataset = dataset.map(parse_tfrecord_fn)

print("Checking raw TFRecord data...")
for i, (image, boxes, labels) in enumerate(dataset.take(5)):
    print(f"\nImage {i}:")
    print(f"  Image shape: {image.shape}")
    print(f"  Boxes shape: {boxes.shape}")
    print(f"  Labels shape: {labels.shape}")
    print(f"  Labels values: {labels.numpy()}")
    print(f"  Boxes: {boxes.numpy()}")

print("\n\nNow testing the full pipeline...")
# Now test the full pipeline
def preprocess_fn(image, boxes, labels):
    image = tf.image.resize(image, IMAGE_SIZE)
    return image, boxes, labels

def to_targets(image, boxes, labels):
    num_boxes = tf.shape(boxes)[0]
    boxes_padded = tf.pad(boxes, [[0, MAX_DETECTIONS - num_boxes], [0, 0]])[:MAX_DETECTIONS]
    
    # Pad labels with -1 (invalid class), then handle in one-hot
    labels_padded = tf.pad(labels, [[0, MAX_DETECTIONS - num_boxes]], constant_values=-1)[:MAX_DETECTIONS]
    
    # Create one-hot: depth = NUM_CLASSES + 1 (for background/padding at index 0)
    # Valid labels are 0-4, padding is -1
    # Shift valid labels by +1 so: -1->0 (bg), 0->1 (person), 1->2 (bicycle), etc.
    labels_shifted = labels_padded + 1  # Now: 0=bg/padding, 1=person, 2=bicycle, ...
    labels_onehot = tf.one_hot(labels_shifted, NUM_CLASSES + 1)[:, 1:]  # Remove background class
    
    # Valid mask: 1 for real detections, 0 for padding
    valid = tf.cast(labels_padded >= 0, tf.float32)
    
    return image, (boxes_padded, labels_onehot, valid)

dataset = tf.data.TFRecordDataset(TFRECORD_PATH)
dataset = dataset.map(parse_tfrecord_fn)
dataset = dataset.map(preprocess_fn)
dataset = dataset.map(to_targets)
dataset = dataset.batch(BATCH_SIZE)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

# Check shapes
for batch in dataset.take(2):
    images, targets = batch
    boxes, classes, valid = targets
    print("Images shape:", images.shape)
    print("Boxes shape:", boxes.shape)
    print("Classes shape:", classes.shape)
    print("Valid shape:", valid.shape)
    print("Valid values sample:", valid.numpy()[0])
    print("Classes sample:", classes.numpy()[0])
    print("---")