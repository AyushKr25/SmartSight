import tensorflow as tf

dataset = tf.data.TFRecordDataset('data/coco/val_filtered.tfrecord')
for i, record in enumerate(dataset.take(3)):
    example = tf.train.Example()
    example.ParseFromString(record.numpy())
    print('Record', i)
    print('  filename:', example.features.feature['image/filename'].bytes_list.value[0].decode())
    print('  height:', example.features.feature['image/height'].int64_list.value[0])
    print('  width:', example.features.feature['image/width'].int64_list.value[0])
    labels = example.features.feature['image/object/class/label'].int64_list.value
    texts = example.features.feature['image/object/class/text'].bytes_list.value
    print('  objects:', len(labels))
    for l, t in zip(labels, texts):
        print('    class', l, ':', t.decode())