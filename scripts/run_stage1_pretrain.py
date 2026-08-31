"""
# 执行该一键启动命令，覆盖默认超参数，并锁定 𝝅³ 空间度量损失系数为最高加权 (2.5)
python scripts/run_stage1_pretrain.py \
    --h5_train_path /path/to/your/aria_digital_twin_train.h5 \
    --save_dir checkpoints/stage1_experiment_rvq6 \
    --num_slots 12 \
    --sid_length 6 \
    --batch_size 64 \
    --lr 5e-4 \
    --beta 2.5 \
    --wandb_project ActiveSpatialIntelligence_V1
"""


# scripts/run_stage1_pretrain.py
import os
import sys
import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
try:
    import wandb
    WANDB_IMPORT_ERROR = None
except ImportError:
    wandb = None
    WANDB_IMPORT_ERROR = None
except Exception as exc:
    wandb = None
    WANDB_IMPORT_ERROR = exc

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 导入我们已经优雅拆分出的系统核心组件
from models.rvq_engine import ResidualQuantizerEngine
from losses.spatial_losses import compute_gsbs_total_loss
from losses.spatial_losses import (
    temporal_slot_set_consistency,
    cross_view_spatial_consistency,
    sid_cross_view_edit_distance,
)
from data_pipeline.dataset import EmbodiedSpatialDataset

def parse_args():
    parser = argparse.ArgumentParser(description="GSBS-Agent Stage 1: Slot-RVQ-VAE Pretraining Loop")
    # 数据与磁盘路径配置
    parser.add_argument("--h5_train_path", type=str, required=True, help="训练集 HDF5 特征库路径")
    parser.add_argument("--h5_val_path", type=str, default=None, help="验证集 HDF5 特征库路径")
    parser.add_argument("--save_dir", type=str, default="checkpoints/stage1", help="权重保存根目录")
    
    # 网络架构超参数
    parser.add_argument("--num_slots", type=int, default=12, help="吸附实体插槽 Slot 的总数量；室内场景建议做 4/8/12 消融")
    parser.add_argument("--slot_dim", type=int, default=256, help="Slot 向量的通道维度")
    parser.add_argument("--sid_length", type=int, default=6, help="自学习离散 SID 的 Token 串长度 (推荐 4-8)")
    parser.add_argument("--codebook_size", type=int, default=1024, help="RVQ 码本向量字典尺寸")
    parser.add_argument("--img_size", type=int, default=64, help="模型处理的分辨率宽高")
    parser.add_argument("--slot_noise_std", type=float, default=0.0, help="训练时 Slot 初始噪声倍率；0 表示 deterministic")
    parser.add_argument("--mask_entropy_weight", type=float, default=0.001, help="像素 assignment 熵正则权重")
    parser.add_argument("--mask_tv_weight", type=float, default=0.0, help="可选 mask TV 正则权重")
    parser.add_argument("--slot_diversity_weight", type=float, default=0.1, help="slot 向量去同质化正则权重")
    parser.add_argument("--mask_balance_weight", type=float, default=0.5, help="slot 总覆盖率均衡约束权重")
    parser.add_argument("--slot_reconstruction_weight", type=float, default=0.25, help="每个 slot 对其负责像素的重建约束权重")
    parser.add_argument("--temporal_consistency_weight", type=float, default=0.1, help="连续帧 slot 集合一致性损失权重；sequence_length=1 时不生效")
    parser.add_argument("--cross_view_consistency_weight", type=float, default=0.1, help="跨视角 world geometry/projected-mask consistency 权重")
    parser.add_argument("--cross_view_temperature", type=float, default=0.1, help="跨视角 slot soft assignment temperature")
    parser.add_argument("--decoder_pixel_feature_dim", type=int, default=0, choices=(0, 3, 768), help="decoder 局部上下文通道：0=关闭，3=RGB，768=SigLIP；默认关闭以保持 slot 重建的因果性")
    parser.add_argument("--quantization_warmup_epochs", type=int, default=10, help="先用连续 slot 训练、再逐步接入 RVQ 的 epoch 数")

    # 训练策略超参数
    parser.add_argument("--epochs", type=int, default=50, help="总训练 Epoch 数")
    parser.add_argument("--batch_size", type=int, default=32, help="单个 GPU 上的 Batch 大小")
    parser.add_argument("--lr", type=float, default=4e-4, help="初始学习率 (推荐使用 AdamW)")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader 多进程 Worker 数")
    parser.add_argument("--sequence_length", type=int, default=1, help="每个样本读取的连续帧窗口长度")
    parser.add_argument("--frame_stride", type=int, default=1, help="连续帧窗口内的采样间隔")
    parser.add_argument("--index_all_frames", action="store_true", help="为每个可用起点建立训练样本，而不是每个 episode 只取第一个窗口")
    
    # Loss 矩阵权重均衡系数 (对应我们推演的四个子问题科学损失)
    parser.add_argument("--alpha", type=float, default=1.0, help="RGB 视觉重建损失权重")
    parser.add_argument("--beta", type=float, default=2.0, help="π³ 空间几何度量损失权重 (核心驱动)")
    parser.add_argument("--gamma", type=float, default=1.5, help="SigLIP 文本语义锚定损失权重")
    parser.add_argument("--delta", type=float, default=0.1, help="RVQ 码本承诺约束损失权重")

    # 监控与可视化
    parser.add_argument("--wandb_project", type=str, default="ActiveSpatialIntelligence", help="Wandb 项目名称")
    parser.add_argument("--wandb_run_name", type=str, default="Stage1_Slot_RVQ_Pretrain", help="Wandb Run 名称")
    parser.add_argument("--wandb_mode", type=str, default=None, choices=["online", "offline", "disabled"], help="Wandb 运行模式；默认使用环境变量 WANDB_MODE")
    parser.add_argument("--require_wandb", action="store_true", help="要求 wandb 必须可用，否则直接终止训练")
    parser.add_argument("--log_interval", type=int, default=10, help="每隔多少个 Batch 打印一次 Log")
    parser.add_argument("--vis_interval", type=int, default=100, help="每隔多少个 Batch 上传一次视觉重构图像对比")
    parser.add_argument("--val_interval", type=int, default=1, help="每隔多少个 Epoch 运行一次验证")
    parser.add_argument("--val_split", type=float, default=0.1, help="未提供 h5_val_path 时，从训练集切出的验证比例")
    parser.add_argument("--log_media_samples", type=int, default=2, help="每次向 Wandb 上传的样本数量")
    
    return parser.parse_args()

def flatten_temporal_batch(batch_data):
    """Flatten [B, S, C, H, W] windows into [B*S, C, H, W] for frame-wise Stage 1 training."""
    rgb = batch_data["frames"]["rgb"]
    if rgb.dim() != 5:
        return batch_data

    bsz, seq_len = rgb.shape[:2]
    batch_data["_temporal_shape"] = (bsz, seq_len)
    for key in ("rgb", "depth", "normal"):
        value = batch_data["frames"][key]
        batch_data["frames"][key] = value.reshape(bsz * seq_len, *value.shape[2:])
    if "depth_valid_mask" in batch_data["frames"]:
        value = batch_data["frames"]["depth_valid_mask"]
        batch_data["frames"]["depth_valid_mask"] = value.reshape(bsz * seq_len, *value.shape[2:])
    siglip = batch_data["siglip_features"]
    batch_data["siglip_features"] = siglip.reshape(bsz * seq_len, *siglip.shape[2:])
    return batch_data

def move_batch_to_device(batch_data, device):
    batch_data["frames"]["rgb"] = batch_data["frames"]["rgb"].to(device, non_blocking=True)
    batch_data["frames"]["depth"] = batch_data["frames"]["depth"].to(device, non_blocking=True)
    batch_data["frames"]["normal"] = batch_data["frames"]["normal"].to(device, non_blocking=True)
    if "depth_valid_mask" in batch_data["frames"]:
        batch_data["frames"]["depth_valid_mask"] = batch_data["frames"]["depth_valid_mask"].to(device, non_blocking=True)
    batch_data["siglip_features"] = batch_data["siglip_features"].to(device, non_blocking=True)
    for key in ("is_first", "is_last", "is_terminal"):
        if key in batch_data and torch.is_tensor(batch_data[key]):
            batch_data[key] = batch_data[key].to(device, non_blocking=True)
    for key in ("cam_pose", "camera_pose_world", "ego_motion", "cam_intrinsics"):
        if key in batch_data and torch.is_tensor(batch_data[key]):
            batch_data[key] = batch_data[key].to(device, non_blocking=True)
    return batch_data

def _prepare_sequence_batch(batch_data):
    rgb = batch_data["frames"]["rgb"]
    if rgb.dim() != 5:
        return None
    return {
        "rgb": rgb,
        "depth": batch_data["frames"]["depth"],
        "normal": batch_data["frames"]["normal"],
        "siglip": batch_data["siglip_features"],
        "is_first": batch_data.get("is_first"),
        "cam_intrinsics": batch_data.get("cam_intrinsics"),
        "cam_pose": batch_data.get("camera_pose_world", batch_data.get("cam_pose")),
    }

def _temporal_consistency_metric(outputs, batch_data):
    if outputs["object_slots"].dim() != 4:
        return outputs["object_slots"].new_zeros(())
    return temporal_slot_set_consistency(outputs["object_slots"])

def wandb_is_active():
    return wandb is not None and getattr(wandb, "run", None) is not None

def _as_scalar(value):
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return value.detach().item()
    if isinstance(value, (float, int)):
        return float(value)
    return None

def collect_scalar_losses(loss_dict):
    scalars = {}
    for key, value in loss_dict.items():
        scalar = _as_scalar(value)
        if scalar is not None:
            scalars[key] = scalar
    return scalars

def fuse_slot_reconstructions(outputs, recon_masks):
    masks = recon_masks.detach()
    fused_rgb = (outputs["recon_rgb"].detach() * masks).sum(dim=1)
    fused_depth = (outputs["recon_pi3_depth"].detach() * masks).sum(dim=1)
    fused_normal = (outputs["recon_pi3_normal"].detach() * masks).sum(dim=1)
    return fused_rgb, fused_depth, fused_normal


def _rgb_frequency_metrics(pred, target):
    pred = pred.detach().float().clamp(0.0, 1.0)
    target = target.detach().float().clamp(0.0, 1.0)
    channels = pred.shape[1]
    lap = pred.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    sx = pred.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    sy = sx.transpose(0, 1)
    def grouped(kernel):
        return kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    pred_lap = F.conv2d(pred, grouped(lap), padding=1, groups=channels)
    target_lap = F.conv2d(target, grouped(lap), padding=1, groups=channels)
    pred_x = F.conv2d(pred, grouped(sx), padding=1, groups=channels)
    target_x = F.conv2d(target, grouped(sx), padding=1, groups=channels)
    pred_y = F.conv2d(pred, grouped(sy), padding=1, groups=channels)
    target_y = F.conv2d(target, grouped(sy), padding=1, groups=channels)
    mse = F.mse_loss(pred, target).clamp_min(1e-12)
    return {
        "rgb_mse": mse.item(),
        "rgb_psnr": (-10.0 * torch.log10(mse)).item(),
        "rgb_high_frequency_l1": F.l1_loss(pred_lap, target_lap).item(),
        "rgb_gradient_l1": (F.l1_loss(pred_x, target_x) + F.l1_loss(pred_y, target_y)).mul(0.5).item(),
    }

def compute_reconstruction_metrics(outputs, batch_data, loss_dict, codebook_size):
    recon_rgb, recon_depth, recon_normal = fuse_slot_reconstructions(outputs, loss_dict["recon_masks"])
    gt_rgb = batch_data["frames"]["rgb"].detach()
    gt_depth = batch_data["frames"]["depth"].detach()
    gt_normal = batch_data["frames"]["normal"].detach()

    normal_pred = F.normalize(recon_normal, dim=1, eps=1e-6)
    normal_gt = F.normalize(gt_normal, dim=1, eps=1e-6)
    masks = loss_dict["recon_masks"].detach().clamp_min(1e-8)
    sid_tokens = outputs["sid_tokens"].detach()
    layer_usages = []
    sid_layer_unique = []
    for layer_idx in range(sid_tokens.shape[-1]):
        unique_count = int(torch.unique(sid_tokens[..., layer_idx]).numel())
        sid_layer_unique.append(unique_count)
        layer_usages.append(float(unique_count) / float(max(1, codebook_size)))
    mask_count = masks.shape[1]
    mask_entropy = 0.0
    if mask_count > 1:
        mask_entropy = (-(masks * masks.log()).sum(dim=1).mean() / math.log(mask_count)).item()

    metrics = {
        "rgb_mae": F.l1_loss(recon_rgb, gt_rgb).item(),
        "depth_mae": F.l1_loss(recon_depth, gt_depth).item(),
        "normal_cosine": F.cosine_similarity(normal_pred, normal_gt, dim=1).mean().item(),
        "mask_entropy": mask_entropy,
        "sid_unique_tokens": float(torch.unique(sid_tokens).numel()),
        "sid_code_usage_fraction": float(sum(layer_usages) / max(1, len(layer_usages))),
        "recon_rgb_min": recon_rgb.amin().item(),
        "recon_rgb_max": recon_rgb.amax().item(),
        "recon_normal_norm": F.normalize(recon_normal, dim=1, eps=1e-6).norm(dim=1).mean().item(),
        "mask_sum_error": (masks.sum(dim=1) - 1.0).abs().mean().item(),
    }
    metrics.update(_rgb_frequency_metrics(recon_rgb, gt_rgb))
    for layer_idx, unique_count in enumerate(sid_layer_unique):
        metrics[f"sid_layer_{layer_idx}_unique"] = float(unique_count)
        metrics[f"sid_layer_{layer_idx}_usage_fraction"] = float(unique_count) / float(max(1, codebook_size))
    # These diagnostics distinguish genuine spatial assignment from a loss
    # solution in which all slots emit the same global image.  A useful slot
    # normally has non-zero coverage and spatial variance; near-zero variance
    # for every slot is the signature of uniform masks.
    for slot_idx in range(mask_count):
        slot_mask = masks[:, slot_idx]
        metrics[f"slot_{slot_idx}_coverage"] = slot_mask.mean().item()
        metrics[f"slot_{slot_idx}_spatial_std"] = slot_mask.flatten(1).std(dim=1).mean().item()
    if mask_count > 1:
        flattened_masks = masks.flatten(2)
        left = flattened_masks.unsqueeze(2)
        right = flattened_masks.unsqueeze(1)
        intersection = torch.minimum(left, right).sum(dim=-1)
        union = torch.maximum(left, right).sum(dim=-1).clamp_min(1e-8)
        overlap = intersection / union
        off_diagonal = ~torch.eye(mask_count, device=masks.device, dtype=torch.bool)
        metrics["slot_pairwise_mask_overlap"] = overlap[:, off_diagonal].mean().item()
        metrics["slot_pairwise_mask_overlap_max"] = overlap[:, off_diagonal].amax(dim=-1).mean().item()
    if mask_count > 1 and "quantized_slots" in outputs:
        slot_vectors = F.normalize(outputs["quantized_slots"].detach(), dim=-1, eps=1e-6)
        gram = torch.matmul(slot_vectors, slot_vectors.transpose(1, 2))
        off_diagonal = ~torch.eye(mask_count, device=gram.device, dtype=torch.bool)
        metrics["slot_pairwise_cosine_abs_mean"] = gram[:, off_diagonal].abs().mean().item()
    return metrics

def _image_array(tensor, mode):
    tensor = torch.nan_to_num(tensor.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if mode == "depth":
        tensor = tensor[:1]
        valid = tensor[torch.isfinite(tensor)]
        if valid.numel() > 0:
            low = torch.quantile(valid, 0.02)
            high = torch.quantile(valid, 0.98)
            denom = (high - low).clamp_min(1e-6)
            tensor = ((tensor - low) / denom).clamp(0.0, 1.0)
        else:
            tensor = torch.zeros_like(tensor)
        tensor = tensor.repeat(3, 1, 1)
    elif mode == "mask":
        # Masks are already probabilities in [0, 1]. Keep their absolute
        # opacity values instead of applying the per-image depth stretch.
        tensor = tensor[:1].clamp(0.0, 1.0).repeat(3, 1, 1)
    elif mode == "normal":
        tensor = tensor[:3]
        if tensor.amin() < 0.0:
            tensor = (tensor + 1.0) * 0.5
        else:
            min_value = tensor.amin()
            max_value = tensor.amax()
            if (max_value - min_value) > 1e-6:
                tensor = (tensor - min_value) / (max_value - min_value)
        tensor = tensor.clamp(0.0, 1.0)
    else:
        tensor = tensor[:3]
        if tensor.amin() < 0.0 or tensor.amax() > 1.0:
            min_value = tensor.amin()
            max_value = tensor.amax()
            if (max_value - min_value) > 1e-6:
                tensor = (tensor - min_value) / (max_value - min_value)
        tensor = tensor.clamp(0.0, 1.0)
    image = tensor.permute(1, 2, 0).numpy()
    return (image * 255.0).round().clip(0, 255).astype(np.uint8)

def _feature_norm_image(feature_map):
    feature_map = torch.nan_to_num(feature_map.detach().cpu().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if feature_map.dim() == 3:
        feature_map = feature_map.norm(dim=0, keepdim=True)
    return _image_array(feature_map, "depth")

def log_reconstruction_media(prefix, batch_data, outputs, loss_dict, step, args):
    """Log fused reconstructions and the decoder output for every slot.

    ``loss_dict["recon_masks"]`` contains the softmax-normalized masks used
    by the reconstruction loss. Using those masks here makes the slot media
    directly comparable to the fused images and avoids visualizing raw mask
    logits as if they were probabilities. Slot keys use a stable
    ``<prefix>/slot_<index>/<field>`` layout so W&B groups all fields for a
    slot together.
    """
    if not wandb_is_active() or args.log_media_samples <= 0:
        return

    recon_rgb, recon_depth, recon_normal = fuse_slot_reconstructions(outputs, loss_dict["recon_masks"])
    masks = loss_dict["recon_masks"].detach()
    slot_rgb = outputs["recon_rgb"].detach()
    slot_depth = outputs["recon_pi3_depth"].detach()
    slot_normal = outputs["recon_pi3_normal"].detach()
    if masks.dim() != 5 or masks.shape[2] != 1:
        raise ValueError(f"recon_masks must be [B, S, 1, H, W], got {tuple(masks.shape)}")
    if slot_rgb.shape[:2] != masks.shape[:2] or slot_depth.shape[:2] != masks.shape[:2] or slot_normal.shape[:2] != masks.shape[:2]:
        raise ValueError(
            "slot decoder outputs and recon_masks must have matching [B, S] dimensions"
        )
    sample_count = min(args.log_media_samples, batch_data["frames"]["rgb"].shape[0])
    media = {
        f"{prefix}/input_rgb": [],
        f"{prefix}/input_depth": [],
        f"{prefix}/input_normal": [],
        f"{prefix}/recon_rgb": [],
        f"{prefix}/recon_depth": [],
        f"{prefix}/recon_normal": [],
        f"{prefix}/slot_assignment": [],
    }

    for sample_idx in range(sample_count):
        caption = f"sample={sample_idx}"
        media[f"{prefix}/input_rgb"].append(
            wandb.Image(_image_array(batch_data["frames"]["rgb"][sample_idx], "rgb"), caption=f"{caption} input rgb")
        )
        media[f"{prefix}/input_depth"].append(
            wandb.Image(_image_array(batch_data["frames"]["depth"][sample_idx], "depth"), caption=f"{caption} input depth")
        )
        media[f"{prefix}/input_normal"].append(
            wandb.Image(_image_array(batch_data["frames"]["normal"][sample_idx], "normal"), caption=f"{caption} input normal")
        )
        media.setdefault(f"{prefix}/input_siglip_feature_norm", []).append(
            wandb.Image(_feature_norm_image(batch_data["siglip_features"][sample_idx]), caption=f"{caption} SigLIP feature norm")
        )
        media[f"{prefix}/recon_rgb"].append(
            wandb.Image(_image_array(recon_rgb[sample_idx], "rgb"), caption=f"{caption} reconstructed rgb")
        )
        media[f"{prefix}/recon_depth"].append(
            wandb.Image(_image_array(recon_depth[sample_idx], "depth"), caption=f"{caption} reconstructed depth")
        )
        media[f"{prefix}/recon_normal"].append(
            wandb.Image(_image_array(recon_normal[sample_idx], "normal"), caption=f"{caption} reconstructed normal")
        )
        slot_assignment = masks[sample_idx].argmax(dim=0).float() / float(max(1, masks.shape[1] - 1))
        media[f"{prefix}/slot_assignment"].append(
            wandb.Image(_image_array(slot_assignment, "depth"), caption=f"{caption} slot argmax")
        )

        # Keep the decoder's per-slot RGB/depth/normal output visible on its
        # own, and add mask-applied views to make foreground/background
        # leakage immediately obvious. The mask is broadcast over channels
        # by PyTorch and is the same normalized mask used for fusion above.
        for slot_idx in range(masks.shape[1]):
            slot_prefix = f"{prefix}/slot_{slot_idx}"
            slot_mask = masks[sample_idx, slot_idx]
            slot_rgb_image = slot_rgb[sample_idx, slot_idx]
            slot_depth_image = slot_depth[sample_idx, slot_idx]
            slot_normal_image = slot_normal[sample_idx, slot_idx]
            media.setdefault(f"{slot_prefix}/mask", []).append(
                wandb.Image(
                    _image_array(slot_mask, "mask"),
                    caption=f"{caption} slot {slot_idx} mask",
                )
            )
            media.setdefault(f"{slot_prefix}/rgb", []).append(
                wandb.Image(
                    _image_array(slot_rgb_image, "rgb"),
                    caption=f"{caption} slot {slot_idx} rgb",
                )
            )
            media.setdefault(f"{slot_prefix}/depth", []).append(
                wandb.Image(
                    _image_array(slot_depth_image, "depth"),
                    caption=f"{caption} slot {slot_idx} depth",
                )
            )
            media.setdefault(f"{slot_prefix}/normal", []).append(
                wandb.Image(
                    _image_array(slot_normal_image, "normal"),
                    caption=f"{caption} slot {slot_idx} normal",
                )
            )
            media.setdefault(f"{slot_prefix}/masked_rgb", []).append(
                wandb.Image(
                    _image_array(slot_rgb_image * slot_mask, "rgb"),
                    caption=f"{caption} slot {slot_idx} masked rgb",
                )
            )
            media.setdefault(f"{slot_prefix}/masked_depth", []).append(
                wandb.Image(
                    _image_array(slot_depth_image * slot_mask, "depth"),
                    caption=f"{caption} slot {slot_idx} masked depth",
                )
            )
            media.setdefault(f"{slot_prefix}/masked_normal", []).append(
                wandb.Image(
                    _image_array(slot_normal_image * slot_mask, "normal"),
                    caption=f"{caption} slot {slot_idx} masked normal",
                )
            )

    wandb.log(media, step=step)

def log_scalar_dict(prefix, values, step):
    if not wandb_is_active():
        return
    wandb.log({f"{prefix}/{key}": value for key, value in values.items()}, step=step)

def forward_and_loss(model, batch_data, args):
    epoch = getattr(args, "_current_epoch", 1)
    if args.quantization_warmup_epochs > 0:
        quantization_strength = min(1.0, float(epoch) / float(args.quantization_warmup_epochs))
    else:
        quantization_strength = 1.0
    sequence_batch = _prepare_sequence_batch(batch_data)
    if sequence_batch is not None:
        outputs = model.forward_sequence(
            sequence_batch["rgb"], sequence_batch["depth"],
            sequence_batch["normal"], sequence_batch["siglip"],
            quantization_strength=quantization_strength,
            reset_on_first=sequence_batch["is_first"] if sequence_batch["is_first"] is not None else None,
        )
        # Compute the existing reconstruction objective frame-wise while
        # retaining sequence outputs for temporal consistency.
        bsz, seq_len = sequence_batch["rgb"].shape[:2]
        # Keep the original batch object frame-wise for the existing logging
        # and reconstruction metric contracts after the temporal forward has
        # finished. The temporal loss has already been computed above.
        flatten_temporal_batch(batch_data)
        flat_batch = batch_data
        temporal_loss = _temporal_consistency_metric(outputs, batch_data)
        cross_view = None
        if sequence_batch["cam_intrinsics"] is not None and sequence_batch["cam_pose"] is not None:
            cross_view = cross_view_spatial_consistency(
                outputs["object_slots"], outputs["recon_masks"],
                sequence_batch["depth"], sequence_batch["cam_intrinsics"],
                sequence_batch["cam_pose"], temperature=args.cross_view_temperature,
            )
        else:
            zero = outputs["object_slots"].sum() * 0.0
            cross_view = {"total": zero, "world_geometry": zero, "projected_mask": zero, "slot_assignment": zero}
        sid_edit = sid_cross_view_edit_distance(outputs["sid_tokens"])
        flat_outputs = {}
        for key, value in outputs.items():
            if torch.is_tensor(value) and value.dim() > 0 and value.shape[:2] == (bsz, seq_len):
                flat_outputs[key] = value.reshape(bsz * seq_len, *value.shape[2:])
            else:
                flat_outputs[key] = value
        frame_outputs = flat_outputs
    else:
        frame_outputs = model(
            rgb_img=batch_data["frames"]["rgb"],
            pi3_depth=batch_data["frames"]["depth"],
            pi3_normal=batch_data["frames"]["normal"],
            siglip_features=batch_data["siglip_features"],
            quantization_strength=quantization_strength,
        )
        outputs = frame_outputs
        flat_batch = batch_data
        temporal_loss = outputs["object_slots"].new_zeros(())
        zero = outputs["object_slots"].sum() * 0.0
        cross_view = {"total": zero, "world_geometry": zero, "projected_mask": zero, "slot_assignment": zero}
        sid_edit = zero
    loss_dict = compute_gsbs_total_loss(
        model_outputs=frame_outputs,
        batch_data=flat_batch,
        alpha=args.alpha, beta=args.beta, gamma=args.gamma, delta=args.delta,
        mask_entropy_weight=args.mask_entropy_weight,
        mask_tv_weight=args.mask_tv_weight,
        slot_diversity_weight=args.slot_diversity_weight,
        mask_balance_weight=args.mask_balance_weight,
        slot_reconstruction_weight=args.slot_reconstruction_weight,
    )
    loss_dict["temporal_consistency"] = temporal_loss
    loss_dict["cross_view_consistency"] = cross_view["total"]
    loss_dict["cross_view_world_geometry"] = cross_view["world_geometry"]
    loss_dict["cross_view_projected_mask"] = cross_view["projected_mask"]
    loss_dict["cross_view_assignment_entropy"] = cross_view["slot_assignment"]
    loss_dict["sid_cross_view_edit_distance"] = sid_edit
    loss_dict["total_loss"] = (
        loss_dict["total_loss"]
        + args.temporal_consistency_weight * temporal_loss
        + args.cross_view_consistency_weight * cross_view["total"]
    )
    # Logging and the existing reconstruction metrics operate frame-wise.
    # The temporal forward and consistency loss above still use the unflattened
    # sequence, but the public return remains the established frame contract.
    return frame_outputs, loss_dict

def train_one_epoch(model, dataloader, optimizer, device, args, epoch):
    model.train()
    total_epoch_loss = 0.0
    metric_sums = {}
    num_batches = 0
    
    # 工业级高可读可读性进度条配置
    progress_bar = tqdm(dataloader, desc=f"🎬 Epoch {epoch}/{args.epochs} [Train]", leave=False)
    
    for batch_idx, batch_data in enumerate(progress_bar):
        batch_data = move_batch_to_device(batch_data, device)
        
        optimizer.zero_grad()
        
        # 2-3. 前向传播并解算联合损失矩阵
        outputs, loss_dict = forward_and_loss(model, batch_data, args)
        
        # 4. 反向传播与梯度裁剪 (防止 VQ 瓶颈层梯度爆炸)
        loss_dict["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        current_loss = loss_dict["total_loss"].item()
        total_epoch_loss += current_loss
        num_batches += 1
        
        # 更新终端动态进度条状态
        progress_bar.set_postfix({"Total_Loss": f"{current_loss:.4f}"})
        scalar_losses = collect_scalar_losses(loss_dict)
        recon_metrics = compute_reconstruction_metrics(outputs, batch_data, loss_dict, args.codebook_size)
        recon_metrics["temporal_consistency"] = float(loss_dict["temporal_consistency"].detach())
        for key, value in {**scalar_losses, **recon_metrics}.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)
        
        # 5. 定期向云端仪表盘日志打点 (Wandb Logs)
        global_step = (epoch - 1) * len(dataloader) + batch_idx
        if global_step % args.log_interval == 0:
            log_scalar_dict("train", {**scalar_losses, **recon_metrics, "epoch": epoch}, step=global_step)
            
        # 6. 🚀 关键亮点：定期可视化插槽分割与 3D 重建效果
        if global_step % args.vis_interval == 0:
            log_reconstruction_media("train/media", batch_data, outputs, loss_dict, step=global_step, args=args)

    if num_batches == 0:
        return {"total_loss": float("nan")}
    return {key: value / num_batches for key, value in metric_sums.items()}

@torch.no_grad()
def validate_one_epoch(model, dataloader, device, args, epoch, step):
    if dataloader is None:
        return None

    model.eval()
    metric_sums = {}
    num_batches = 0
    progress_bar = tqdm(dataloader, desc=f"🔎 Epoch {epoch}/{args.epochs} [Val]", leave=False)

    for batch_idx, batch_data in enumerate(progress_bar):
        batch_data = move_batch_to_device(batch_data, device)
        outputs, loss_dict = forward_and_loss(model, batch_data, args)
        scalar_losses = collect_scalar_losses(loss_dict)
        recon_metrics = compute_reconstruction_metrics(outputs, batch_data, loss_dict, args.codebook_size)
        recon_metrics["temporal_consistency"] = float(loss_dict["temporal_consistency"].detach())
        current_loss = scalar_losses.get("total_loss", float("nan"))
        progress_bar.set_postfix({"Total_Loss": f"{current_loss:.4f}"})

        for key, value in {**scalar_losses, **recon_metrics}.items():
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)

        if batch_idx == 0:
            log_reconstruction_media("val/media", batch_data, outputs, loss_dict, step=step, args=args)
        num_batches += 1

    if num_batches == 0:
        return {"total_loss": float("nan")}
    metrics = {key: value / num_batches for key, value in metric_sums.items()}
    metrics["epoch"] = epoch
    log_scalar_dict("val", metrics, step=step)
    return metrics

def format_metric_line(metrics):
    if metrics is None:
        return "无验证集"
    keys = ("total_loss", "loss_rgb", "loss_geometry", "loss_siglip", "depth_mae", "normal_cosine")
    parts = []
    for key in keys:
        if key in metrics:
            parts.append(f"{key}={metrics[key]:.5f}")
    return " | ".join(parts) if parts else "无可用指标"

def build_datasets(args):
    train_dataset = EmbodiedSpatialDataset(
        h5_path=args.h5_train_path,
        is_training=True,
        sequence_length=args.sequence_length,
        frame_stride=args.frame_stride,
        index_all_frames=args.index_all_frames,
        target_size=(args.img_size, args.img_size),
    )
    datasets_to_close = [train_dataset]

    if args.h5_val_path:
        val_dataset = EmbodiedSpatialDataset(
            h5_path=args.h5_val_path,
            is_training=False,
            sequence_length=args.sequence_length,
            frame_stride=args.frame_stride,
            index_all_frames=args.index_all_frames,
            target_size=(args.img_size, args.img_size),
        )
        datasets_to_close.append(val_dataset)
        return train_dataset, val_dataset, datasets_to_close

    val_dataset = None
    if args.val_split > 0.0 and len(train_dataset) > 1:
        val_len = max(1, int(round(len(train_dataset) * args.val_split)))
        val_len = min(val_len, len(train_dataset) - 1)
        train_len = len(train_dataset) - val_len
        train_dataset, val_dataset = random_split(
            train_dataset,
            [train_len, val_len],
            generator=torch.Generator().manual_seed(2026),
        )
    return train_dataset, val_dataset, datasets_to_close

def init_wandb(args):
    if args.wandb_mode is not None:
        os.environ["WANDB_MODE"] = args.wandb_mode

    if wandb is None:
        message = "wandb is not installed; continuing without experiment logging."
        if WANDB_IMPORT_ERROR is not None:
            message = f"wandb import failed ({WANDB_IMPORT_ERROR}); continuing without experiment logging."
        if args.require_wandb:
            raise RuntimeError(message)
        print(message)
        return

    mode = args.wandb_mode or os.environ.get("WANDB_MODE")
    if mode == "disabled" and args.require_wandb:
        raise RuntimeError("--require_wandb cannot be used with wandb disabled mode.")

    wandb.init(
        project=args.wandb_project,
        name=args.wandb_run_name,
        config=vars(args),
        mode=args.wandb_mode,
    )

def validate_args(args):
    if args.log_interval < 1:
        raise ValueError("--log_interval must be >= 1")
    if args.vis_interval < 1:
        raise ValueError("--vis_interval must be >= 1")
    if args.val_interval < 1:
        raise ValueError("--val_interval must be >= 1")
    if not 0.0 <= args.val_split < 1.0:
        raise ValueError("--val_split must be in [0.0, 1.0)")
    if args.log_media_samples < 0:
        raise ValueError("--log_media_samples must be >= 0")
    if args.img_size < 8:
        raise ValueError("--img_size must be >= 8")
    if args.num_slots < 1:
        raise ValueError("--num_slots must be >= 1")
    if args.slot_noise_std < 0:
        raise ValueError("--slot_noise_std must be >= 0")
    if args.mask_entropy_weight < 0 or args.mask_tv_weight < 0:
        raise ValueError("mask regularization weights must be >= 0")
    if args.slot_diversity_weight < 0:
        raise ValueError("--slot_diversity_weight must be >= 0")
    if args.mask_balance_weight < 0 or args.slot_reconstruction_weight < 0:
        raise ValueError("mask balance and slot reconstruction weights must be >= 0")
    if args.quantization_warmup_epochs < 0:
        raise ValueError("--quantization_warmup_epochs must be >= 0")
    if args.temporal_consistency_weight < 0:
        raise ValueError("--temporal_consistency_weight must be >= 0")

def main():
    args = parse_args()
    validate_args(args)
    os.makedirs(args.save_dir, exist_ok=True)

    # 1. 先校验并打开数据集；避免路径/schema 错误时创建空的 W&B run。
    train_dataset, val_dataset, datasets_to_close = build_datasets(args)
    drop_last = len(train_dataset) >= args.batch_size
    train_dataloader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), drop_last=drop_last
    )
    val_dataloader = None
    if val_dataset is not None:
        val_dataloader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), drop_last=False
        )
    print(
        f"📦 数据装载完毕。训练样本数: 【{len(train_dataset)}】 | "
        f"验证样本数: 【{len(val_dataset) if val_dataset is not None else 0}】 | "
        f"sequence_length={args.sequence_length}, frame_stride={args.frame_stride}"
    )

    # 2. 探查硬件卡槽环境
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ 系统检测完毕，GSBS 前端感知引擎将部署在计算卡: 【{device}】 上进行流水线作业")
    
    # 3. 实例化离散时空向量标记化网络类
    model = ResidualQuantizerEngine(
        num_slots=args.num_slots,
        slot_dim=args.slot_dim,
        sid_length=args.sid_length,
        codebook_size=args.codebook_size,
        target_h=args.img_size,
        target_w=args.img_size,
        slot_noise_std=args.slot_noise_std,
        decoder_pixel_feature_dim=args.decoder_pixel_feature_dim,
    ).to(device)
    
    # 4. 配置稳健的具身基础优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 5. 数据和模型均已就绪后再开启 Wandb，避免失败启动污染实验面板。
    init_wandb(args)
    
    best_loss = float('inf')
    
    # --- 主循环控制引擎 (Main Training Loop) ---
    print("🚀 GSBS-Agent 第一阶段纯视觉自监督重构与语义锚定预训练正式启航！")
    try:
        for epoch in range(1, args.epochs + 1):
            args._current_epoch = epoch
            train_metrics = train_one_epoch(model, train_dataloader, optimizer, device, args, epoch)
            epoch_loss = train_metrics["total_loss"]
            global_step = epoch * max(1, len(train_dataloader))
            epoch_log = {**train_metrics, "epoch": epoch}
            log_scalar_dict("train_epoch", epoch_log, step=global_step)

            val_metrics = None
            if val_dataloader is not None and args.val_interval > 0 and epoch % args.val_interval == 0:
                val_metrics = validate_one_epoch(model, val_dataloader, device, args, epoch, step=global_step)

            monitor_loss = val_metrics["total_loss"] if val_metrics is not None else epoch_loss
            print(
                f"📊 Epoch {epoch:02d}/{args.epochs:02d} 结束 ──> "
                f"Train: {format_metric_line(train_metrics)} | Val: {format_metric_line(val_metrics)}"
            )
            
            # 定期对全局进行权重镜像备份 (Periodic Saved Checkpoints)
            checkpoint_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": args,
                "loss": monitor_loss,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }
            
            # 始终保持并刷新最好的模型权重 (Best Weight Saver)
            if monitor_loss < best_loss:
                best_loss = monitor_loss
                best_path = os.path.join(args.save_dir, "gsbs_front_best.pth")
                torch.save(checkpoint_state, best_path)
                print(f"💾 检测到更优信念收敛，已自动覆盖并保存最佳权重至: {best_path}")
                
            # 每 10 个 Epoch 留存一个阶段性历史快照
            if epoch % 10 == 0:
                epoch_path = os.path.join(args.save_dir, f"gsbs_front_epoch_{epoch}.pth")
                torch.save(checkpoint_state, epoch_path)
                
    except KeyboardInterrupt:
        print("\n🛑 训练被人类管理员手动拦截中断，正在紧急保存当前的现场快照...")
        interrupted_path = os.path.join(args.save_dir, "gsbs_front_interrupted.pth")
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
        }, interrupted_path)
        print(f"💾 现场权重已安全封存在: {interrupted_path}，随时可支持无损断点续训。")
        
    finally:
        # 优雅清理关闭磁盘大文件数据流句柄
        for dataset in datasets_to_close:
            dataset.close()
        if wandb_is_active():
            wandb.finish()
        print("🏁 第一阶段自监督训练工作流全盘安全关闭。")

if __name__ == "__main__":
    main()

# ./venv/bin/python scripts/run_stage1_pretrain.py \
#     --h5_train_path assets/h5_data/adt_demo \
#     --save_dir checkpoints/stage1_adt_demo \
#     --num_slots 4 \
#     --slot_dim 64 \
#     --sid_length 4 \
#     --codebook_size 128 \
#     --img_size 64 \
#     --batch_size 1 \
#     --epochs 100000 \
#     --index_all_frames \
#     --val_split 0.5 \
#     --wandb_project ActiveSpatialIntelligence_V1 \
#     --wandb_run_name stage1_adt_demo \
#     --wandb_mode offline \
#     --require_wandb \
#     --log_interval 1 \
#     --vis_interval 1 \
#     --log_media_samples 1
