import tensorflow as tf
import os
import io
import argparse
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description="Manual OXE image/action decoding inspection helper")
    parser.add_argument("--tfrecord_file", type=str, required=True, help="Path to one TFRecord shard")
    args = parser.parse_args()

    dataset = tf.data.TFRecordDataset(args.tfrecord_file)
    for raw_record in dataset.take(1):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        
        images = example.features.feature['steps/observation/image'].bytes_list.value
        print("Number of frames in episode:", len(images))
        
        first_image_bytes = images[0]
        image = Image.open(io.BytesIO(first_image_bytes))
        print("Image size:", image.size, "mode:", image.mode)
        
        state = example.features.feature['steps/observation/state'].float_list.value
        print("State flattened len:", len(state), "per frame:", len(state) / len(images))
        
        rot = example.features.feature['steps/action/rotation_delta'].float_list.value
        print("Rot flattened len:", len(rot), "per frame:", len(rot) / len(images))


if __name__ == "__main__":
    main()
