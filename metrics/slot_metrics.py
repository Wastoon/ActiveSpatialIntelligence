import torch


def slot_mask_overlap(masks):
    """Compute pairwise soft IoU for masks [B,S,1,H,W]."""
    if masks.dim() != 5 or masks.shape[2] != 1:
        raise ValueError(f"masks must be [B,S,1,H,W], got {tuple(masks.shape)}")
    masks = masks.float().clamp_min(0.0)
    left = masks.flatten(2).unsqueeze(2)
    right = masks.flatten(2).unsqueeze(1)
    intersection = torch.minimum(left, right).sum(dim=-1)
    union = torch.maximum(left, right).sum(dim=-1).clamp_min(1e-8)
    iou = intersection / union
    slots = masks.shape[1]
    off = ~torch.eye(slots, device=masks.device, dtype=torch.bool)
    off_values = iou[:, off]
    coverage = masks.mean(dim=(-1, -2, -3))
    return {
        "pairwise_soft_iou": iou,
        "mean_overlap": off_values.mean() if off_values.numel() else iou.new_zeros(()),
        "max_overlap": off_values.amax(dim=-1).mean() if off_values.numel() else iou.new_zeros(()),
        "active_slot_fraction": (coverage > 1e-3).float().mean(),
        "coverage": coverage,
    }


def slot_bbox_from_mask(mask, depth, intrinsics, camera_pose_world, depth_valid=None, mask_quantile=0.9):
    """Lift one soft slot mask to a world-space metric bbox.

    Returns center/size in the same world coordinate convention as ADT GT.
    This is an evaluation proxy, not a training label.
    """
    if mask.dim() != 2 or depth.dim() != 2 or intrinsics.shape != (3, 3):
        raise ValueError("mask/depth must be HW and intrinsics must be 3x3")
    h, w = depth.shape
    yy, xx = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype), indexing="ij"
    )
    z = depth
    if not 0.0 <= mask_quantile < 1.0:
        raise ValueError(f"mask_quantile must be in [0,1), got {mask_quantile}")
    finite_mask = torch.isfinite(mask) & (mask > 0.0)
    if finite_mask.any():
        threshold = torch.quantile(mask[finite_mask], mask_quantile)
    else:
        threshold = mask.new_tensor(float("inf"))
    selected = finite_mask & (mask >= threshold)
    # Always retain a small top-confidence support if quantile ties or a very
    # flat attention map make the quantile support too broad.
    if int(selected.sum()) > max(16, int(mask.numel() * 0.35)):
        keep = max(4, int(mask.numel() * 0.05))
        values, indices = torch.topk(mask.flatten(), min(keep, mask.numel()))
        selected = torch.zeros_like(mask, dtype=torch.bool).flatten()
        selected[indices] = torch.isfinite(values) & (values > 0.0)
        selected = selected.view_as(mask)
    valid = torch.isfinite(z) & (z > 1e-6) & selected
    if depth_valid is not None:
        valid = valid & depth_valid.bool()
    if not valid.any():
        return {"valid": torch.tensor(False, device=depth.device), "center": torch.zeros(3, device=depth.device), "size": torch.zeros(3, device=depth.device)}
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    points = torch.stack(((xx - cx) * z / fx, (yy - cy) * z / fy, z), dim=-1)
    points = points[valid]
    weights = mask[valid].float().clamp_min(1e-4)
    world = torch.cat([points, torch.ones_like(points[:, :1])], dim=-1)
    world = (camera_pose_world @ world.t()).t()[:, :3]
    lo = world.amin(dim=0)
    hi = world.amax(dim=0)
    return {"valid": torch.tensor(True, device=depth.device), "center": 0.5 * (lo + hi), "size": (hi - lo).clamp_min(0.0), "weight": weights.sum()}


def match_slot_bboxes_to_gt(pred_boxes, gt_boxes, gt_valid=None):
    """Greedy center/size normalized matching for evaluation-only diagnostics."""
    pred = torch.as_tensor(pred_boxes).float()
    gt = torch.as_tensor(gt_boxes).float()
    if pred.dim() != 2 or pred.shape[-1] != 6 or gt.dim() != 2 or gt.shape[-1] != 6:
        raise ValueError("pred_boxes and gt_boxes must be [N,6]")
    valid = torch.isfinite(gt).all(dim=-1)
    if gt_valid is not None:
        valid = valid & torch.as_tensor(gt_valid).bool()
    gt_idx = torch.where(valid)[0]
    if not gt_idx.numel() or not pred.shape[0]:
        return {"matches": [], "mean_center_error": float("nan"), "mean_size_error": float("nan")}
    cost = torch.cdist(pred[:, :3], gt[gt_idx, :3])
    pred_used, gt_used, matches = set(), set(), []
    for flat in torch.argsort(cost.flatten()).tolist():
        pi = flat // cost.shape[1]
        gi = flat % cost.shape[1]
        if pi in pred_used or gi in gt_used:
            continue
        pred_used.add(pi); gt_used.add(gi)
        matches.append((pi, int(gt_idx[gi])))
    center_errors = [float(torch.linalg.vector_norm(pred[pi, :3] - gt[gi, :3])) for pi, gi in matches]
    size_errors = [float(torch.abs(pred[pi, 3:] - gt[gi, 3:]).mean()) for pi, gi in matches]
    return {"matches": matches, "mean_center_error": sum(center_errors) / len(center_errors) if center_errors else float("nan"), "mean_size_error": sum(size_errors) / len(size_errors) if size_errors else float("nan")}

