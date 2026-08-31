import torch
import torch.nn.functional as F


def _as_sequence_depth(depth):
    """Normalize [B,T,C,H,W] depth to [B,T,H,W]."""
    if depth.dim() != 5:
        raise ValueError(f"depth must be [B,T,C,H,W], got {tuple(depth.shape)}")
    if depth.shape[2] == 1:
        return depth[:, :, 0]
    # The current ADT loader expands scalar depth to 3 channels. Use Z when
    # callers provide a real XYZ point-like tensor, otherwise the first plane.
    return depth[:, :, 2] if depth.shape[2] >= 3 else depth[:, :, 0]


def _sequence_world_centers(masks, depth, intrinsics, poses, eps=1e-6):
    """Estimate differentiable world-frame slot centers from masks/depth.

    This is deliberately a soft centroid rather than an OBB. It is used for
    training consistency; the memory buffer remains responsible for robust
    OBB extraction and persistent IDs at inference time.
    """
    if masks.dim() != 6 or masks.shape[2] < 1:
        raise ValueError(f"masks must be [B,T,S,1,H,W], got {tuple(masks.shape)}")
    B, T, S, _, H, W = masks.shape
    z = _as_sequence_depth(depth).to(dtype=masks.dtype)
    if intrinsics.shape != (B, T, 3, 3) or poses.shape != (B, T, 4, 4):
        raise ValueError(
            f"expected intrinsics [B,T,3,3] and poses [B,T,4,4], got "
            f"{tuple(intrinsics.shape)} and {tuple(poses.shape)}"
        )
    y, x = torch.meshgrid(
        torch.arange(H, device=masks.device, dtype=masks.dtype),
        torch.arange(W, device=masks.device, dtype=masks.dtype),
        indexing="ij",
    )
    x = x.view(1, 1, 1, H, W)
    y = y.view(1, 1, 1, H, W)
    fx = intrinsics[:, :, 0, 0].view(B, T, 1, 1, 1).clamp_min(eps)
    fy = intrinsics[:, :, 1, 1].view(B, T, 1, 1, 1).clamp_min(eps)
    cx = intrinsics[:, :, 0, 2].view(B, T, 1, 1, 1)
    cy = intrinsics[:, :, 1, 2].view(B, T, 1, 1, 1)
    z = z.unsqueeze(2)
    valid = torch.isfinite(z) & (z > eps)
    weights = masks[:, :, :, 0].clamp_min(0.0) * valid.to(masks.dtype)
    xc = (x - cx) * z / fx
    yc = (y - cy) * z / fy
    ones = torch.ones_like(z)
    points_cam = torch.stack([xc, yc, z, ones], dim=-1)
    points_cam = points_cam.expand(B, T, S, H, W, 4)
    pose = poses.unsqueeze(2).unsqueeze(3).unsqueeze(3).expand(B, T, S, H, W, 4, 4)
    points_world = torch.matmul(points_cam.unsqueeze(-2), pose.transpose(-1, -2)).squeeze(-2)[..., :3]
    denom = weights.sum(dim=(-1, -2), keepdim=True).clamp_min(eps)
    denom = denom.squeeze(-1).squeeze(-1).unsqueeze(-1)
    centers = (points_world * weights.unsqueeze(-1)).sum(dim=(-3, -2)) / denom
    valid_slot = (weights.sum(dim=(-1, -2)) > eps)
    return centers, valid_slot


def cross_view_spatial_consistency(
    object_slots, masks, depth, intrinsics, poses, temperature=0.1
):
    """Compute differentiable cross-view object-state consistency.

    Slot indices are not assumed to be identities. A soft assignment from the
    current slot set to the previous set is built from slot-feature cosine
    similarity. The loss then compares world-frame centers under that
    assignment and checks whether source masks remain supported after
    reprojection into the next camera.

    Returns a dict with ``total``, ``world_geometry``, ``projected_mask`` and
    ``slot_assignment`` diagnostics.
    """
    if object_slots.dim() != 4 or masks.dim() != 6:
        raise ValueError(
            f"object_slots must be [B,T,S,D] and masks [B,T,S,1,H,W], got "
            f"{tuple(object_slots.shape)} and {tuple(masks.shape)}"
        )
    B, T, S, D = object_slots.shape
    if T < 2:
        zero = object_slots.sum() * 0.0
        return {"total": zero, "world_geometry": zero, "projected_mask": zero, "slot_assignment": zero}
    centers, valid_slots = _sequence_world_centers(masks, depth, intrinsics, poses)
    slots = F.normalize(object_slots, dim=-1, eps=1e-6)
    pair_losses = []
    reprojection_losses = []
    assignment_entropy = []
    for t in range(1, T):
        similarity = torch.einsum("bsd,bud->bsu", slots[:, t], slots[:, t - 1])
        assignment = F.softmax(similarity / max(float(temperature), 1e-4), dim=-1)
        assignment = assignment / assignment.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        predicted_prev = torch.einsum("bsu,bud->bsd", assignment, centers[:, t - 1])
        center_error = (centers[:, t] - predicted_prev).abs().mean(dim=-1)
        # A source slot may match any previous slot; use its assignment mass
        # over valid previous slots as a conservative confidence.
        prev_valid = valid_slots[:, t - 1].to(assignment.dtype)
        confidence = (assignment * prev_valid.unsqueeze(1)).sum(dim=-1)
        pair_losses.append((center_error * confidence).sum() / confidence.sum().clamp_min(1.0))
        assignment_entropy.append((-(assignment.clamp_min(1e-8) * assignment.clamp_min(1e-8).log()).sum(-1)).mean())

        # Project source-frame pixels through world coordinates into the next
        # camera and sample the matched target mask. This tests spatial
        # correspondence rather than only latent-vector similarity.
        _, _, _, _, H, W = masks.shape
        z = _as_sequence_depth(depth)[:, t - 1]
        y, x = torch.meshgrid(
            torch.arange(H, device=masks.device, dtype=masks.dtype),
            torch.arange(W, device=masks.device, dtype=masks.dtype),
            indexing="ij",
        )
        x = x.view(1, H, W).expand(B, -1, -1)
        y = y.view(1, H, W).expand(B, -1, -1)
        k0, k1 = intrinsics[:, t - 1], intrinsics[:, t]
        p0, p1 = poses[:, t - 1], poses[:, t]
        z_safe = torch.nan_to_num(z, nan=0.0).clamp_min(1e-6)
        xc = (x - k0[:, 0, 2].view(B, 1, 1)) * z_safe / k0[:, 0, 0].view(B, 1, 1).clamp_min(1e-6)
        yc = (y - k0[:, 1, 2].view(B, 1, 1)) * z_safe / k0[:, 1, 1].view(B, 1, 1).clamp_min(1e-6)
        ones = torch.ones_like(z_safe)
        points0 = torch.stack([xc, yc, z_safe, ones], dim=-1).view(B, H * W, 4)
        world = torch.bmm(points0, p0.transpose(1, 2))
        camera1 = torch.bmm(world, torch.linalg.inv(p1).transpose(1, 2))
        z1 = camera1[..., 2].clamp_min(1e-6)
        u1 = camera1[..., 0] / z1 * k1[:, 0, 0].unsqueeze(1) + k1[:, 0, 2].unsqueeze(1)
        v1 = camera1[..., 1] / z1 * k1[:, 1, 1].unsqueeze(1) + k1[:, 1, 2].unsqueeze(1)
        grid = torch.stack([2.0 * u1 / max(W - 1, 1) - 1.0, 2.0 * v1 / max(H - 1, 1) - 1.0], dim=-1)
        target_masks = masks[:, t, :, 0]
        matched_target = torch.einsum("bsu,buhw->bshw", assignment, target_masks)
        source_masks = masks[:, t - 1, :, 0]
        grid = grid.unsqueeze(1).expand(B, S, H * W, 2).reshape(B * S, H, W, 2)
        sampled = F.grid_sample(matched_target.reshape(B * S, 1, H, W), grid, align_corners=True, padding_mode="zeros").reshape(B, S, H, W)
        in_bounds = (grid.abs() <= 1.0).all(dim=-1).reshape(B, S, H, W)
        valid_proj = in_bounds & torch.isfinite(z).unsqueeze(1) & (z.unsqueeze(1) > 0)
        overlap = (source_masks * sampled * valid_proj).sum(dim=(-1, -2)) / (source_masks * valid_proj).sum(dim=(-1, -2)).clamp_min(1e-6)
        reprojection_losses.append((1.0 - overlap).mean())
    geometry = torch.stack(pair_losses).mean()
    projected = torch.stack(reprojection_losses).mean()
    return {
        "total": geometry + projected,
        "world_geometry": geometry,
        "projected_mask": projected,
        "slot_assignment": torch.stack(assignment_entropy).mean(),
    }


def sid_cross_view_edit_distance(sid_tokens):
    """Metric-only normalized SID edit distance under best slot matching."""
    if sid_tokens.dim() != 4:
        raise ValueError(f"sid_tokens must be [B,T,S,L], got {tuple(sid_tokens.shape)}")
    if sid_tokens.shape[1] < 2:
        return sid_tokens.new_zeros((), dtype=torch.float32)
    values = []
    for t in range(1, sid_tokens.shape[1]):
        a = sid_tokens[:, t].unsqueeze(2)
        b = sid_tokens[:, t - 1].unsqueeze(1)
        distances = (a != b).float().mean(dim=-1)
        values.append(distances.min(dim=-1).values.mean())
    return torch.stack(values).mean()


def temporal_slot_set_consistency(slot_sequences):
    """Permutation-tolerant consistency for consecutive slot sets.

    Args:
        slot_sequences: [B, T, S, D] continuous object-slot features.
    Returns:
        Scalar symmetric soft nearest-neighbour cosine loss.

    Slot indices are exchangeable in Slot Attention, so comparing slot ``i``
    to slot ``i`` would incorrectly penalize a harmless permutation.  The
    soft nearest-neighbour form is differentiable and does not use GT labels.
    It encourages the set of discovered entities to remain stable across a
    short window without pretending that slot index is an identity.
    """
    if slot_sequences.dim() != 4:
        raise ValueError(
            f"slot_sequences must be [B,T,S,D], got {tuple(slot_sequences.shape)}"
        )
    if slot_sequences.shape[1] < 2:
        return slot_sequences.new_zeros(())
    slots = F.normalize(slot_sequences, dim=-1, eps=1e-6)
    current = slots[:, 1:]
    previous = slots[:, :-1]
    similarity = torch.einsum("btsd,btud->btsu", current, previous)
    # For every slot in either adjacent frame, match it to its closest slot
    # in the other frame. This is symmetric and permutation-tolerant.
    forward = 1.0 - similarity.max(dim=-1).values
    backward = 1.0 - similarity.max(dim=-2).values
    return 0.5 * (forward.mean() + backward.mean())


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
