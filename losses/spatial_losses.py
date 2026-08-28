import torch
import torch.nn.functional as F


def _masked_mean(value, valid=None):
    if valid is None:
        return value.mean()
    valid = valid.to(dtype=value.dtype)
    while valid.dim() < value.dim():
        valid = valid.unsqueeze(1)
    if valid.shape[1] == 1 and value.shape[1] != 1:
        valid = valid.expand(-1, value.shape[1], *valid.shape[2:])
    return (value * valid).sum() / valid.sum().clamp_min(1.0)


def _depth_valid_mask(batch_data, depth):
    frames = batch_data.get("frames", {})
    valid = frames.get("depth_valid_mask", batch_data.get("depth_valid_mask"))
    if valid is None:
        valid = torch.isfinite(depth) & (depth.abs() > 1e-8)
    else:
        valid = valid.to(device=depth.device, dtype=torch.bool)
        if valid.dim() == depth.dim() and valid.shape[1] > 1:
            valid = valid.any(dim=1, keepdim=True)
    if valid.dim() != 4 or valid.shape[0] != depth.shape[0] or valid.shape[-2:] != depth.shape[-2:]:
        raise ValueError(f"depth valid mask must be [B, 1, H, W] compatible with {tuple(depth.shape)}, got {tuple(valid.shape)}")
    return valid & torch.isfinite(depth).all(dim=1, keepdim=True)


def compute_gsbs_total_loss(model_outputs, batch_data, alpha=1.0, beta=2.0, gamma=1.5,
                            delta=0.1, mask_entropy_weight=0.01, mask_tv_weight=0.0,
                            slot_diversity_weight=0.1, mask_balance_weight=0.1,
                            slot_reconstruction_weight=0.25,
                            detach_siglip_masks=True):
    required = ("recon_rgb", "recon_masks", "recon_pi3_depth", "recon_pi3_normal",
                "pre_quant_features", "commitment_loss")
    missing = [key for key in required if key not in model_outputs]
    if missing:
        raise KeyError(f"missing model outputs: {missing}")
    recon_rgb = model_outputs["recon_rgb"]
    mask_logits = model_outputs["recon_masks"]
    recon_depth = model_outputs["recon_pi3_depth"]
    recon_normal = model_outputs["recon_pi3_normal"]
    pre_quant = model_outputs["pre_quant_features"]
    gt_rgb = batch_data["frames"]["rgb"]
    gt_depth = batch_data["frames"]["depth"]
    gt_normal = batch_data["frames"]["normal"]
    gt_siglip = batch_data["siglip_features"]
    if recon_rgb.dim() != 5 or mask_logits.dim() != 5:
        raise ValueError("slot reconstructions and masks must be [B, S, C, H, W]")
    B, num_slots, channels, H, W = recon_rgb.shape
    expected = {
        "mask_logits": (B, num_slots, 1, H, W),
        "depth": (B, num_slots, gt_depth.shape[1], H, W),
        "normal": (B, num_slots, 3, H, W),
        "pre_quant": (B, num_slots, 768),
    }
    actual = {
        "mask_logits": tuple(mask_logits.shape), "depth": tuple(recon_depth.shape),
        "normal": tuple(recon_normal.shape), "pre_quant": tuple(pre_quant.shape),
    }
    for key, shape in expected.items():
        if actual[key] != shape:
            raise ValueError(f"{key} shape mismatch: expected {shape}, got {actual[key]}")
    if gt_rgb.shape != (B, channels, H, W):
        raise ValueError(f"target RGB shape does not match reconstruction: got {tuple(gt_rgb.shape)}")
    if gt_depth.shape != (B, gt_depth.shape[1], H, W):
        raise ValueError(f"target depth shape does not match reconstruction: got {tuple(gt_depth.shape)}")
    if gt_normal.shape != (B, 3, H, W):
        raise ValueError(f"target normal shape does not match reconstruction: got {tuple(gt_normal.shape)}")
    if gt_siglip.shape != (B, 768, H, W):
        raise ValueError(f"SigLIP target must be {(B, 768, H, W)}, got {tuple(gt_siglip.shape)}")
    if not torch.isfinite(recon_rgb).all():
        raise ValueError("recon_rgb contains NaN/Inf")

    # Slot Attention already returns a probability distribution over slots at
    # every pixel. Applying softmax a second time would flatten that
    # distribution and directly encourage slot collapse. Keep compatibility
    # with callers that only provide decoder logits.
    if "slot_attention" in model_outputs:
        masks = model_outputs["slot_attention"]
        masks = masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        masks = F.softmax(mask_logits, dim=1)
    fused_rgb = (recon_rgb * masks).sum(dim=1)
    fused_depth = (recon_depth * masks).sum(dim=1)
    fused_normal = F.normalize((recon_normal * masks).sum(dim=1), dim=1, eps=1e-6)
    loss_rgb = F.mse_loss(fused_rgb, gt_rgb)
    # Fused reconstruction alone permits cancellation between slots. Require
    # every slot to reconstruct the pixels it claims, normalized by its own
    # area, so a dominant slot cannot hide inactive/identical decoders.
    slot_rgb_loss = recon_rgb.new_zeros(())
    for s in range(num_slots):
        area = masks[:, s].sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
        slot_rgb_loss = slot_rgb_loss + (
            ((recon_rgb[:, s] - gt_rgb) ** 2) * masks[:, s]
        ).sum() / (area.sum() * channels).clamp_min(1.0)
    slot_rgb_loss = slot_rgb_loss / max(1, num_slots)
    depth_valid = _depth_valid_mask(batch_data, gt_depth)
    loss_depth = _masked_mean((fused_depth - gt_depth).abs(), depth_valid)
    normal_valid = torch.isfinite(gt_normal).all(dim=1, keepdim=True)
    normal_gt = F.normalize(torch.nan_to_num(gt_normal), dim=1, eps=1e-6)
    normal_error = 1.0 - (fused_normal * normal_gt).sum(dim=1, keepdim=True)
    loss_normal = _masked_mean(normal_error.clamp_min(0.0), normal_valid)
    loss_geometry = loss_depth + loss_normal

    loss_siglip = recon_rgb.new_zeros(())
    siglip_masks = masks.detach() if detach_siglip_masks else masks
    for s in range(num_slots):
        mask_s = siglip_masks[:, s]
        mask_sum = mask_s.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        pooled = (gt_siglip * mask_s).sum(dim=(-2, -1)) / mask_sum.squeeze(-1).squeeze(-1)
        loss_siglip = loss_siglip + (1.0 - F.cosine_similarity(pre_quant[:, s], pooled, dim=-1)).mean()
    loss_siglip = loss_siglip / max(1, num_slots)

    probs = masks.clamp_min(1e-8)
    mask_entropy = -(probs * probs.log()).sum(dim=1).mean()
    mask_tv = (masks[..., 1:, :] - masks[..., :-1, :]).abs().mean()
    mask_tv = mask_tv + (masks[..., :, 1:] - masks[..., :, :-1]).abs().mean()
    coverage = masks.mean(dim=(-1, -2)).squeeze(-1)
    target_coverage = torch.full_like(coverage, 1.0 / float(num_slots))
    mask_balance = F.kl_div(
        coverage.clamp_min(1e-8).log(), target_coverage,
        reduction="batchmean",
    )
    # Weak symmetry breaking for interchangeable slot vectors. This is not
    # an instance-label loss and remains applicable to open-set data.
    slot_diversity = recon_rgb.new_zeros(())
    # Apply separation before quantization as well. Once all slots choose the
    # same hard code, a loss on quantized vectors has almost no useful path
    # back to the object discovery stage.
    diversity_slots = model_outputs.get("object_slots", model_outputs.get("quantized_slots"))
    quantized_slots = model_outputs.get("quantized_slots")
    if diversity_slots is not None and num_slots > 1:
        normalized_slots = F.normalize(diversity_slots, dim=-1, eps=1e-6)
        gram = torch.matmul(normalized_slots, normalized_slots.transpose(1, 2))
        off_diagonal = ~torch.eye(num_slots, device=gram.device, dtype=torch.bool)
        slot_diversity = gram[:, off_diagonal].pow(2).mean()
    else:
        slot_diversity = recon_rgb.new_zeros(())
    # We minimize the total objective: a positive entropy coefficient therefore
    # favors decisive slot assignments.  A negative coefficient would reward
    # uniform masks and recreate the collapse that this regularizer is meant to
    # discourage.
    mask_regularization = (mask_entropy_weight * mask_entropy
                           + mask_tv_weight * mask_tv
                           + slot_diversity_weight * slot_diversity
                           + mask_balance_weight * mask_balance
                           + slot_reconstruction_weight * slot_rgb_loss)
    commitment = model_outputs["commitment_loss"]
    total = (alpha * loss_rgb + beta * loss_geometry + gamma * loss_siglip
             + delta * commitment + mask_regularization)
    return {
        "total_loss": total, "loss_rgb": loss_rgb, "loss_geometry": loss_geometry,
        "loss_geometry_depth": loss_depth, "loss_geometry_normal": loss_normal,
        "loss_siglip": loss_siglip, "commitment_loss": commitment,
        "mask_entropy": mask_entropy, "mask_tv": mask_tv,
        "mask_regularization": mask_regularization,
        "slot_diversity": slot_diversity,
        "mask_balance": mask_balance,
        "slot_rgb_loss": slot_rgb_loss,
        "depth_valid_fraction": depth_valid.float().mean(), "recon_masks": masks,
    }
