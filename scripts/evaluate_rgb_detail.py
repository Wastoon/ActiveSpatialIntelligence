"""Measure RGB reconstruction fidelity, including high-frequency detail."""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_pipeline.dataset import EmbodiedSpatialDataset
from models.rvq_engine import ResidualQuantizerEngine
from scripts.run_stage1_pretrain import compute_reconstruction_metrics, forward_and_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved = checkpoint.get("args")
    saved = vars(saved) if hasattr(saved, "__dict__") else (saved or {})
    get = lambda name, default: saved.get(name, default)
    model = ResidualQuantizerEngine(
        num_slots=int(get("num_slots", 12)), slot_dim=int(get("slot_dim", 256)),
        sid_length=int(get("sid_length", 6)), codebook_size=int(get("codebook_size", 1024)),
        target_h=int(get("img_size", 64)), target_w=int(get("img_size", 64)),
        decoder_pixel_feature_dim=int(get("decoder_pixel_feature_dim", 0)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    image_size = int(get("img_size", 64))
    dataset = EmbodiedSpatialDataset(args.h5_path, target_size=(image_size, image_size), index_all_frames=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    loss_args = SimpleNamespace(
        quantization_warmup_epochs=0, _current_epoch=1, alpha=1.0, beta=2.0, gamma=1.5, delta=0.1,
        mask_entropy_weight=float(get("mask_entropy_weight", 0.001)),
        mask_tv_weight=float(get("mask_tv_weight", 0.0)),
        slot_diversity_weight=float(get("slot_diversity_weight", 0.1)),
        mask_balance_weight=float(get("mask_balance_weight", 0.5)),
        slot_reconstruction_weight=float(get("slot_reconstruction_weight", 0.25)),
        temporal_consistency_weight=0.0,
    )
    keys = ("rgb_mae", "rgb_mse", "rgb_psnr", "rgb_high_frequency_l1",
            "rgb_gradient_l1", "slot_pairwise_mask_overlap", "slot_pairwise_cosine_abs_mean")
    totals, count = {key: 0.0 for key in keys}, 0
    with torch.no_grad():
        for batch in loader:
            def move(value):
                if isinstance(value, dict):
                    return {key: move(item) for key, item in value.items()}
                return value.to(device) if torch.is_tensor(value) else value
            batch = move(batch)
            outputs, losses = forward_and_loss(model, batch, loss_args)
            metrics = compute_reconstruction_metrics(outputs, batch, losses, int(get("codebook_size", 1024)))
            for key in keys:
                if key in metrics:
                    totals[key] += float(metrics[key])
            count += 1
    print(json.dumps({key: value / max(1, count) for key, value in totals.items()}, indent=2))


if __name__ == "__main__":
    main()
