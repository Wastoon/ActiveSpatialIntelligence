import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
import argparse

import torch
import sys
PI3_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party", "Pi3")
if PI3_ROOT not in sys.path:
    sys.path.append(PI3_ROOT)
from data_pipeline.pi3_wrapper import Pi3GeometryExtractor


def main():
    parser = argparse.ArgumentParser(description="Manual TFRecord + Pi3 smoke helper")
    parser.add_argument("--raw_dir", type=str, required=True, help="Directory containing bridge-train.tfrecord shards")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--allow_uninitialized_pi3",
        action="store_true",
        help="Developer-only: run with random Pi3 weights if the checkpoint is missing.",
    )
    args = parser.parse_args()

    tfrecord_files = [os.path.join(args.raw_dir, f) for f in os.listdir(args.raw_dir) if f.startswith("bridge-train.tfrecord")]
    tfrecord_files.sort()
    if not tfrecord_files:
        raise FileNotFoundError(f"No bridge-train.tfrecord shards found in {args.raw_dir}")

    dataset = tf.data.TFRecordDataset(tfrecord_files)
    print("TF initialized")

    extractor = Pi3GeometryExtractor(device=args.device, allow_uninitialized=args.allow_uninitialized_pi3)
    print("Torch and Pi3 initialized")

    for raw_record in dataset.take(1):
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        T = len(example.features.feature['steps/observation/image'].bytes_list.value)
        
        print(f"Running Pi3 on {T} frames...")
        dummy_frames = torch.rand(1, T, 3, 224, 224, device=args.device)
        depth, normal, pose_pred, point_cloud, world_point_cloud, intrinsics = extractor.extract_geometry(dummy_frames)
        print(
            "Pi3 Done.",
            tuple(depth.shape),
            tuple(normal.shape),
            tuple(pose_pred.shape),
            tuple(point_cloud.shape),
            tuple(world_point_cloud.shape),
            tuple(intrinsics.shape),
        )


if __name__ == "__main__":
    main()
