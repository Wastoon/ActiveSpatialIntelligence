import tensorflow as tf
import os
import argparse


def main():
    parser = argparse.ArgumentParser(description="Inspect episode lengths in an OXE TFRecord directory")
    parser.add_argument("--raw_dir", type=str, required=True, help="Directory containing bridge-train.tfrecord shards")
    parser.add_argument("--limit", type=int, default=5, help="Number of examples to inspect")
    args = parser.parse_args()

    tfrecord_files = [os.path.join(args.raw_dir, f) for f in os.listdir(args.raw_dir) if f.startswith("bridge-train.tfrecord")]
    tfrecord_files.sort()
    if not tfrecord_files:
        raise FileNotFoundError(f"No bridge-train.tfrecord shards found in {args.raw_dir}")

    dataset = tf.data.TFRecordDataset(tfrecord_files)
    for i, raw_record in enumerate(dataset.take(args.limit)):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        image_bytes_list = example.features.feature['steps/observation/image'].bytes_list.value
        print(f"Episode {i}, T = {len(image_bytes_list)}")


if __name__ == "__main__":
    main()
