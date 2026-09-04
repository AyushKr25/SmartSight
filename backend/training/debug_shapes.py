import os
import tensorflow as tf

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

def preprocess_fn(image, boxes, labels):
    image = tf.image.resize(image, IMAGE_SIZE)
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, boxes, labels

def to_targets(image, boxes, labels):
    num_boxes = tf.shape(boxes)[0]
    boxes_padded = tf.pad(boxes, [[0, MAX_DETECTIONS - num_boxes], [0, 0]])[:MAX_DETECTIONS]
    labels_padded = tf.pad(labels, [[0, MAX_DETECTIONS - num_boxes]])[:MAX_DETECTIONS]
    
    # Debug: print actual label values
    labels_padded = tf.Print(labels_padded, [labels_padded, num_boxes], message="LABELS: ")
    
    labels_onehot = tf.one_hot(labels_padded, NUM_CLASSES + 1)[:, 1:]
    valid = tf.cast(tf.reduce_sum(labels_onehot, axis=-1) > 0, tf.float32)
    
    return image, (boxes_padded, labels_onehot, valid)

dataset = tf.data.TFRecordDataset(TFRECORD_PATH)
dataset = dataset.map(parse_tfrecord_fn, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.map(preprocess_fn, num_parallel_calls=tf.data.AUTOTUNE)
dataset = dataset.map(to_targets, num_parallel_calls=tf.data.AUTOTUNE)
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
    print("---")