import tensorflow_datasets as tfds
import tensorflow as tf
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description="Manual RLDS reading inspection helper")
    parser.add_argument("--data_dir", type=str, required=True, help="Root TFDS directory")
    parser.add_argument("--dataset", type=str, default="bridge/0.1.0", help="Dataset subdirectory")
    args = parser.parse_args()

    print("Testing RLDS reading...")
    builder_dir = os.path.join(args.data_dir, args.dataset)

    b = tfds.builder_from_directory(builder_dir=builder_dir)
    print(b.info)

    ds = b.as_dataset(split='train')
    for episode in ds.take(1):
        steps = episode['steps']
        for step in steps.take(1):
            print("Observation keys:", step['observation'].keys())
            print("Action:", step['action'].shape if hasattr(step['action'], 'shape') else step['action'].keys())


if __name__ == "__main__":
    main()
