"""
Script to filter COCO dataset for selected classes and convert to TFRecord format.
Selected classes: person (1), car (3), dog (18), bicycle (2), traffic light (10)
"""

import json
import os
import hashlib
import io
from PIL import Image
import tensorflow as tf
from pycocotools.coco import COCO

# Class mapping: COCO category_id -> new class_id (0-indexed)
SELECTED_CLASSES = {
    1: 0,   # person
    2: 1,   # bicycle
    3: 2,   # car
    10: 3,  # traffic light
    18: 4,  # dog
}

CLASS_NAMES = ['person', 'bicycle', 'car', 'traffic light', 'dog']

def filter_coco_annotations(coco_annotation_path, output_json_path, image_dir):
    """Filter COCO annotations to only include selected classes."""
    coco = COCO(coco_annotation_path)
    
    # Get image IDs that have at least one annotation from selected classes
    cat_ids = list(SELECTED_CLASSES.keys())
    img_ids = set()
    for cat_id in cat_ids:
        img_ids.update(coco.getImgIds(catIds=[cat_id]))
    
    img_ids = list(img_ids)
    print(f"Found {len(img_ids)} images with selected classes")
    
    # Load full annotations
    with open(coco_annotation_path, 'r') as f:
        data = json.load(f)
    
    # Filter images
    filtered_images = [img for img in data['images'] if img['id'] in img_ids]
    
    # Filter annotations
    filtered_annotations = [ann for ann in data['annotations'] if ann['category_id'] in SELECTED_CLASSES]
    
    # Remap category_ids to 0-indexed
    for ann in filtered_annotations:
        ann['category_id'] = SELECTED_CLASSES[ann['category_id']]
    
    # Filter categories
    filtered_categories = []
    for cat in data['categories']:
        if cat['id'] in SELECTED_CLASSES:
            new_cat = cat.copy()
            new_cat['id'] = SELECTED_CLASSES[cat['id']]
            filtered_categories.append(new_cat)
    
    # Save filtered annotations
    filtered_data = {
        'images': filtered_images,
        'annotations': filtered_annotations,
        'categories': filtered_categories
    }
    
    with open(output_json_path, 'w') as f:
        json.dump(filtered_data, f)
    
    print(f"Filtered data saved to {output_json_path}")
    print(f"Images: {len(filtered_images)}, Annotations: {len(filtered_annotations)}")
    
    return filtered_data


def create_tf_example(image_data, annotations, image_dir, label_map):
    """Create a TFExample proto from image data and annotations."""
    # Read image
    image_path = os.path.join(image_dir, image_data['file_name'])
    with tf.io.gfile.GFile(image_path, 'rb') as fid:
        encoded_image = fid.read()
    
    # Verify image
    encoded_image_io = io.BytesIO(encoded_image)
    image = Image.open(encoded_image_io)
    width, height = image.size
    
    # Check if image format is JPEG
    if image.format != 'JPEG':
        raise ValueError(f'Image format not JPEG: {image.format}')
    
    # Prepare bounding boxes
    xmin = []
    ymin = []
    xmax = []
    ymax = []
    classes = []
    classes_text = []
    
    for ann in annotations:
        if ann['image_id'] != image_data['id']:
            continue
        
        # COCO bbox format: [x, y, width, height] (top-left corner)
        x, y, w, h = ann['bbox']
        
        # Normalize coordinates
        xmin.append(float(x) / width)
        ymin.append(float(y) / height)
        xmax.append(float(x + w) / width)
        ymax.append(float(y + h) / height)
        
        class_id = ann['category_id']
        classes.append(class_id)
        classes_text.append(label_map[class_id].encode('utf8'))
    
    # Create TFExample
    tf_example = tf.train.Example(features=tf.train.Features(feature={
        'image/height': tf.train.Feature(int64_list=tf.train.Int64List(value=[height])),
        'image/width': tf.train.Feature(int64_list=tf.train.Int64List(value=[width])),
        'image/filename': tf.train.Feature(bytes_list=tf.train.BytesList(value=[image_data['file_name'].encode('utf8')])),
        'image/source_id': tf.train.Feature(bytes_list=tf.train.BytesList(value=[str(image_data['id']).encode('utf8')])),
        'image/encoded': tf.train.Feature(bytes_list=tf.train.BytesList(value=[encoded_image])),
        'image/format': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b'jpeg'])),
        'image/object/bbox/xmin': tf.train.Feature(float_list=tf.train.FloatList(value=xmin)),
        'image/object/bbox/xmax': tf.train.Feature(float_list=tf.train.FloatList(value=xmax)),
        'image/object/bbox/ymin': tf.train.Feature(float_list=tf.train.FloatList(value=ymin)),
        'image/object/bbox/ymax': tf.train.Feature(float_list=tf.train.FloatList(value=ymax)),
        'image/object/class/label': tf.train.Feature(int64_list=tf.train.Int64List(value=classes)),
        'image/object/class/text': tf.train.Feature(bytes_list=tf.train.BytesList(value=classes_text)),
    }))
    
    return tf_example


def convert_to_tfrecord(filtered_json_path, image_dir, output_tfrecord_path, label_map):
    """Convert filtered COCO JSON to TFRecord format."""
    with open(filtered_json_path, 'r') as f:
        data = json.load(f)
    
    # Group annotations by image_id
    annotations_by_image = {}
    for ann in data['annotations']:
        if ann['image_id'] not in annotations_by_image:
            annotations_by_image[ann['image_id']] = []
        annotations_by_image[ann['image_id']].append(ann)
    
    writer = tf.io.TFRecordWriter(output_tfrecord_path)
    
    for img_data in data['images']:
        img_id = img_data['id']
        anns = annotations_by_image.get(img_id, [])
        
        try:
            tf_example = create_tf_example(img_data, anns, image_dir, label_map)
            writer.write(tf_example.SerializeToString())
        except Exception as e:
            print(f"Error processing image {img_data['file_name']}: {e}")
            continue
    
    writer.close()
    print(f"TFRecord saved to {output_tfrecord_path}")


def main():
    # Paths
    base_dir = 'data/coco'
    val_annotation_path = os.path.join(base_dir, 'annotations', 'instances_val2017.json')
    filtered_val_json = os.path.join(base_dir, 'annotations', 'instances_val2017_filtered.json')
    val_image_dir = os.path.join(base_dir, 'val2017')
    val_tfrecord = os.path.join(base_dir, 'val_filtered.tfrecord')
    
    # Label map for TFRecord (class_id -> class_name)
    label_map = {v: CLASS_NAMES[v] for v in range(len(CLASS_NAMES))}
    
    # Filter validation annotations
    print("Filtering validation annotations...")
    filter_coco_annotations(val_annotation_path, filtered_val_json, val_image_dir)
    
    # Convert to TFRecord
    print("Converting validation to TFRecord...")
    convert_to_tfrecord(filtered_val_json, val_image_dir, val_tfrecord, label_map)
    
    print("Done!")


if __name__ == '__main__':
    main()