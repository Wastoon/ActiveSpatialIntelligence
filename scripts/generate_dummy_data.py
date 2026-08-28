import os
import h5py
import torch
import numpy as np
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

def parse_args():
    parser = argparse.ArgumentParser(description="Generate developer-only dummy data for GSBS-Agent smoke tests")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "assets" / "h5_data"), help="Output directory")
    parser.add_argument("--num_episodes", type=int, default=2, help="Number of dummy episodes to generate")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for deterministic smoke fixtures")
    parser.add_argument(
        "--allow_dummy_data",
        action="store_true",
        help="Required safety flag. Generated files are invalid for scientific training or evaluation.",
    )
    return parser.parse_args()

def generate_dummy_h5():
    args = parse_args()
    if not args.allow_dummy_data:
        raise RuntimeError(
            "This script emits random placeholder data. Re-run with --allow_dummy_data "
            "only for local smoke tests; never use these files as research evidence."
        )

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    
    T, H, W = 10, 64, 64 # 为了测试跑通，使用 64x64 的小分辨率
    
    for i in range(args.num_episodes):
        h5_path = os.path.join(args.out_dir, f"dummy_ep_{i}.h5")
        
        # Developer-only random fixtures. These validate IO contracts, not model quality.
        # RGB: [T, 3, H, W], normalized 0-1
        rgb = rng.random((T, 3, H, W), dtype=np.float32)
        
        # Depth: [T, 1, H, W], point cloud: [T, 3, H, W]
        depth = (rng.random((T, 1, H, W), dtype=np.float32) * 5.0).astype(np.float32)
        point_cloud = rng.normal(size=(T, 3, H, W)).astype(np.float32)
        
        # Normal: [T, 3, H, W], normalize to unit vector
        normal = rng.normal(size=(T, 3, H, W)).astype(np.float32)
        normal = normal / (np.linalg.norm(normal, axis=1, keepdims=True) + 1e-8)
        
        # SigLIP Features: [T, 768, H, W] (假设已经 interpolate 到了 H, W)
        siglip = rng.normal(size=(T, 768, H, W)).astype(np.float32)
        
        # Ego Motion: [T, 4, 4]
        ego_motion = np.stack([np.eye(4, dtype=np.float32) for _ in range(T)])
        
        # Camera Intrinsics: [T, 3, 3] (数据集读取器需要，虽然原始脚本没有存，这里加上)
        cam_intrinsics = np.stack([np.array([[50, 0, 32], [0, 50, 32], [0, 0, 1]], dtype=np.float32) for _ in range(T)])
        
        with h5py.File(h5_path, "w") as f:
            f.attrs["episode_id"] = f"dummy_ep_{i}"
            
            frames_grp = f.create_group("frames")
            frames_grp.create_dataset("rgb", data=rgb)
            frames_grp.create_dataset("depth", data=depth)
            frames_grp.create_dataset("normal", data=normal)
            frames_grp.create_dataset("point_cloud", data=point_cloud)
            
            f.create_dataset("ego_motion", data=ego_motion)
            f.create_dataset("cam_intrinsics", data=cam_intrinsics)
            f.create_dataset("siglip_features", data=siglip)
            
            # Target actions for Stage 2 (PPO) testing [T]
            # 0: [LOOK_CLOSELY], 1: [MOVE_LEFT], 2: [MOVE_RIGHT], 3: [MOVE_FORWARD], 4: [EXECUTE_GRASP]
            target_actions = rng.integers(0, 5, size=(T,), dtype=np.int64)
            f.create_dataset("robot_action", data=target_actions)
            
        print(f"Generated dummy episode: {h5_path}")

if __name__ == "__main__":
    generate_dummy_h5()
