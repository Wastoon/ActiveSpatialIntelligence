import torch

from metrics.sid_metrics import hierarchical_sid_metrics
from metrics.slot_metrics import match_slot_bboxes_to_gt, slot_bbox_from_mask, slot_mask_overlap


def test_slot_overlap_identical_and_disjoint():
    masks = torch.zeros(1, 2, 1, 4, 4)
    masks[0, 0, 0, :2, :2] = 1
    masks[0, 1, 0, 2:, 2:] = 1
    assert float(slot_mask_overlap(masks)["mean_overlap"]) == 0.0
    masks[0, 1] = masks[0, 0]
    assert float(slot_mask_overlap(masks)["mean_overlap"]) == 1.0


def test_sid_metrics_expose_layer_and_prefix_stats():
    sid = torch.tensor([[[[1, 2, 3], [1, 2, 4]], [[1, 2, 3], [1, 5, 4]]]])
    result = hierarchical_sid_metrics(sid, codebook_size=8)
    assert "layer_0_usage_fraction" in result
    assert "layer_1_change_rate" in result
    assert "prefix_1_collision_rate" in result
    assert "prefix_3_stability" in result


def test_bbox_matching_returns_center_and_size_errors():
    pred = torch.tensor([[0., 0., 0., 1., 1., 1.]])
    gt = torch.tensor([[0., 0., 0., 1., 1., 1.]])
    result = match_slot_bboxes_to_gt(pred, gt, torch.tensor([True]))
    assert result["matches"] == [(0, 0)]
    assert result["mean_center_error"] == 0.0
    assert result["mean_size_error"] == 0.0


def test_slot_bbox_uses_high_confidence_mask_support():
    mask = torch.full((8, 8), 0.01)
    mask[2:4, 3:5] = 1.0
    depth = torch.ones(8, 8)
    intrinsics = torch.tensor([[4., 0., 4.], [0., 4., 4.], [0., 0., 1.]])
    pose = torch.eye(4)
    result = slot_bbox_from_mask(mask, depth, intrinsics, pose)
    assert bool(result["valid"])
    assert float(result["size"].max()) <= 1.0
