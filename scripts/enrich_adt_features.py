"""Add chunked Pi3/SigLIP features to sampled ADT HDF5 files."""
import argparse
import gc
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_pipeline.pi3_wrapper import Pi3GeometryExtractor
from data_pipeline.siglip2_wrapper import SigLIP2FeatureExtractor


def _files(path):
    path = Path(path)
    return [path] if path.is_file() else sorted(path.glob("*.h5"))


def _replace_dataset(group, name, shape, dtype=np.float32):
    if name in group:
        del group[name]
    return group.create_dataset(name, shape=shape, dtype=dtype, compression="gzip")


def _prepare_partial(source, partial, batch_size, device, resume):
    """Create or validate a resumable enrichment file."""
    if partial.exists() and not resume:
        partial.unlink()
    if not partial.exists():
        partial.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, partial)

    with h5py.File(partial, "r+") as h5:
        rgb_ds = h5["frames/rgb"]
        T, C, H, W = rgb_ds.shape
        if C != 3:
            raise ValueError(f"Expected RGB [T,3,H,W], got {rgb_ds.shape}")
        expected = {
            "frames/normal": (T, 3, H, W),
            "frames/point_cloud": (T, 3, H, W),
            "pi3_cam_intrinsics": (T, 3, 3),
            "siglip_features": (T, 768, H // 16, W // 16),
        }
        if "enrichment_frames_completed" not in h5.attrs:
            completed = 0
        else:
            completed = int(h5.attrs["enrichment_frames_completed"])
        for path, shape in expected.items():
            cur = h5
            parts = path.split("/")
            for part in parts[:-1]:
                cur = cur[part]
            name = parts[-1]
            if name not in cur:
                cur.create_dataset(name, shape=shape, dtype=np.float32, compression="gzip")
            elif tuple(cur[name].shape) != tuple(shape):
                raise ValueError(f"Existing {path} has shape {cur[name].shape}, expected {shape}")
        completed = max(0, min(completed, T))
        h5.attrs["learned_features_status"] = "in_progress"
        h5.attrs["feature_batch_size"] = int(batch_size)
        h5.attrs["feature_extraction_device"] = str(device)
        h5.attrs["enrichment_frames_completed"] = completed
        h5.flush()
        return T, completed


def _enrich(source, destination, pi3, siglip, device, batch_size, resume=False, max_frames=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial.h5")
    if max_frames is not None:
        # A bounded run is intentionally written to a separate destination so
        # it can never masquerade as a complete sequence output.
        partial = destination.with_name(destination.stem + f"_first{max_frames}.partial.h5")
        destination = destination.with_name(destination.stem + f"_first{max_frames}.h5")
    T, completed = _prepare_partial(source, partial, batch_size, device, resume)
    limit = T if max_frames is None else min(T, int(max_frames))
    with h5py.File(partial, "r+") as h5:
        rgb_ds = h5["frames/rgb"]
        normal_ds = h5["frames/normal"]
        point_ds = h5["frames/point_cloud"]
        pi3_k_ds = h5["pi3_cam_intrinsics"]
        siglip_ds = h5["siglip_features"]
        for start in range(completed, limit, batch_size):
            end = min(T, start + batch_size)
            print(f"[ADT enrich] {source.name}: frames {start}:{end}/{T} (Pi3 window={batch_size})", flush=True)
            frames = torch.from_numpy(rgb_ds[start:end]).unsqueeze(0).to(device)
            with torch.no_grad():
                _depth, normal, _pose, points, _world, intrinsics = pi3.extract_geometry(frames, max_frames=batch_size)
                dense = siglip.extract_dense_features(frames[0])
            normal_ds[start:end] = normal[0].cpu().numpy()
            point_ds[start:end] = points[0].cpu().numpy()
            pi3_k_ds[start:end] = intrinsics[0].cpu().numpy()
            siglip_ds[start:end] = dense.cpu().numpy()
            del frames, normal, points, intrinsics, dense
            h5.attrs["enrichment_frames_completed"] = int(end)
            h5.flush()
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        if limit == T:
            h5.attrs["learned_features_status"] = "computed"
            h5.attrs["enrichment_frames_completed"] = int(T)
        else:
            h5.attrs["learned_features_status"] = "partial_debug"
        h5.flush()
    if limit == T:
        os.replace(partial, destination)
    elif max_frames is not None:
        # Keep bounded smoke tests inspectable, but mark them explicitly as
        # partial-debug outputs. The remaining frame rows are intentionally
        # uncomputed and must never be used as a training episode.
        os.replace(partial, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--feature_batch_size", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Resume a .partial.h5 enrichment file")
    parser.add_argument("--max_frames", type=int, default=None, help="Debug only: process the first N frames into a separate output")
    parser.add_argument("--device", default=None, choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.feature_batch_size < 1:
        raise ValueError("feature_batch_size must be >= 1")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    files = _files(args.input)
    if not files:
        raise FileNotFoundError(f"No HDF5 files under {args.input}")
    pi3 = Pi3GeometryExtractor(device=device)
    siglip = SigLIP2FeatureExtractor(device=device)
    out_dir = Path(args.out_dir)
    for source in files:
        destination = out_dir / source.name
        saved = _enrich(source, destination, pi3, siglip, device, args.feature_batch_size, args.resume, args.max_frames)
        print(f"Saved {saved}", flush=True)


if __name__ == "__main__":
    main()
