import tensorflow_datasets as tfds
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Manual TFDS/RLDS schema inspection helper")
    parser.add_argument("--data_dir", type=str, required=True, help="Root TFDS directory")
    parser.add_argument("--dataset", type=str, default="bridge/0.1.0", help="Dataset subdirectory")
    args = parser.parse_args()

    print("Testing TFDS reading...")
    builder = tfds.builder_from_directory(os.path.join(args.data_dir, args.dataset))
    dataset = builder.as_dataset(split='train')
    for episode in dataset.take(1):
        print(episode.keys())
        steps = episode['steps']
        for step in steps.take(1):
            print(step.keys())


if __name__ == "__main__":
    main()
