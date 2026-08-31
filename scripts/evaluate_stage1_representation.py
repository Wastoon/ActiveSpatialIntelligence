"""Evaluation-only Stage 1 slot/SID/geometry audit on ADT HDF5."""
import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_pipeline.dataset import EmbodiedSpatialDataset
from metrics.sid_metrics import hierarchical_sid_metrics
from metrics.slot_metrics import match_slot_bboxes_to_gt, slot_bbox_from_mask, slot_mask_overlap
from models.rvq_engine import ResidualQuantizerEngine


def _find_h5(path):
    path = Path(path)
    if path.is_file():
        return path
    files = sorted(path.rglob("*.h5"))
    if not files:
        raise FileNotFoundError(f"No HDF5 file under {path}")
    if len(files) > 1:
        raise ValueError(f"Expected one HDF5 file, found {len(files)} under {path}")
    return files[0]


def _load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    saved_args = checkpoint.get("args")
    values = vars(saved_args) if hasattr(saved_args, "__dict__") else (saved_args or {})
    return checkpoint, values


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--num_slots", type=int, default=None)
    parser.add_argument("--slot_dim", type=int, default=None)
    parser.add_argument("--sid_length", type=int, default=None)
    parser.add_argument("--codebook_size", type=int, default=None)
    parser.add_argument("--sequence_length", type=int, default=1)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--save_json", default=None)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = _args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, saved = _load_checkpoint(args.checkpoint, device)
    get = lambda name, default: getattr(args, name) if getattr(args, name) is not None else saved.get(name, default)
    img_size = int(get("img_size", 64))
    num_slots = int(get("num_slots", 12))
    slot_dim = int(get("slot_dim", 256))
    sid_length = int(get("sid_length", 6))
    codebook_size = int(get("codebook_size", 1024))
    pixel_dim = int(saved.get("decoder_pixel_feature_dim", 0))
    model = ResidualQuantizerEngine(num_slots=num_slots, slot_dim=slot_dim, sid_length=sid_length,
                                    codebook_size=codebook_size, target_h=img_size, target_w=img_size,
                                    decoder_pixel_feature_dim=pixel_dim).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    h5_path = _find_h5(args.h5_path)
    dataset = EmbodiedSpatialDataset(str(h5_path), target_size=(img_size, img_size),
                                      sequence_length=args.sequence_length, frame_stride=args.frame_stride,
                                      index_all_frames=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    overlap_values, center_errors, size_errors, sid_batches = [], [], [], []
    with h5py.File(h5_path, "r") as h5:
        gt = h5["gt_instances_evaluation_only"]
        poses = torch.from_numpy(h5["camera_pose_world"][()]).float().to(device)
        for batch in loader:
            rgb = batch["frames"]["rgb"].to(device)
            depth = batch["frames"]["depth"].to(device)
            normal = batch["frames"]["normal"].to(device)
            siglip = batch["siglip_features"].to(device)
            if rgb.dim() == 5:
                outputs = model.forward_sequence(rgb, depth, normal, siglip)
                masks, sid = outputs["recon_masks"], outputs["sid_tokens"]
                depth_seq = depth
                intrinsics_seq = batch["cam_intrinsics"]
            else:
                outputs = model(rgb, depth, normal, siglip)
                masks, sid = outputs["recon_masks"].unsqueeze(1), outputs["sid_tokens"].unsqueeze(1)
                depth_seq = depth.unsqueeze(1)
                intrinsics_seq = batch["cam_intrinsics"].unsqueeze(1)
            sid_batches.append(sid.cpu())
            overlap_values.append(float(slot_mask_overlap(masks.flatten(0, 1))["mean_overlap"].cpu()))
            indices = batch["frame_indices"].numpy()
            for bi in range(indices.shape[0]):
                for ti, frame_idx in enumerate(indices[bi]):
                    frame_mask, frame_depth = masks[bi, ti, :, 0], depth_seq[bi, ti, 0]
                    k = intrinsics_seq[bi, ti]
                    pred = []
                    for slot_idx in range(frame_mask.shape[0]):
                        box = slot_bbox_from_mask(frame_mask[slot_idx], frame_depth, k.to(device), poses[int(frame_idx)])
                        if bool(box["valid"]):
                            pred.append(torch.cat([box["center"], box["size"]]))
                    pred = torch.stack(pred) if pred else torch.zeros((0, 6), device=device)
                    matched = match_slot_bboxes_to_gt(pred, torch.from_numpy(gt["3d_bboxes"][int(frame_idx)]).to(device),
                                                       torch.from_numpy(gt["3d_bbox_valid"][int(frame_idx)]).to(device))
                    if np.isfinite(matched["mean_center_error"]): center_errors.append(matched["mean_center_error"])
                    if np.isfinite(matched["mean_size_error"]): size_errors.append(matched["mean_size_error"])
    sid_all = torch.cat(sid_batches, dim=0) if sid_batches else torch.zeros((0, 1, num_slots, sid_length), dtype=torch.long)
    report = {"h5_path": str(h5_path), "checkpoint": str(args.checkpoint), "device": str(device),
              "num_samples": len(dataset), "num_slots": num_slots, "sequence_length": args.sequence_length,
              "frame_stride": args.frame_stride, "slot_mean_pairwise_mask_overlap": float(np.mean(overlap_values)) if overlap_values else None,
              "slot_to_gt_mean_center_error_world": float(np.mean(center_errors)) if center_errors else None,
              "slot_to_gt_mean_size_error_world": float(np.mean(size_errors)) if size_errors else None,
              "sid": hierarchical_sid_metrics(sid_all, codebook_size) if sid_all.numel() else {}, "gt_is_evaluation_only": True}
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
