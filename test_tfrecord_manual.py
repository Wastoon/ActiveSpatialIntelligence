import tensorflow as tf
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Manual TFRecord feature inspection helper")
    parser.add_argument("--tfrecord_file", type=str, required=True, help="Path to one TFRecord shard")
    args = parser.parse_args()

    dataset = tf.data.TFRecordDataset(args.tfrecord_file)
    for raw_record in dataset.take(1):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        print(example.features.feature.keys())


if __name__ == "__main__":
    main()
