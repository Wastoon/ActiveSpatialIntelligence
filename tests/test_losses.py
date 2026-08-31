import torch
import pytest

from losses.spatial_losses import (
    compute_gsbs_total_loss,
    temporal_slot_set_consistency,
    cross_view_spatial_consistency,
    sid_cross_view_edit_distance,
)
from models.rvq_engine import ResidualQuantizerEngine


def test_temporal_slot_set_consistency_is_permutation_tolerant():
    frame = torch.randn(2, 4, 8)
    permuted = frame[:, [2, 0, 3, 1]]
    slots = torch.stack([frame, permuted], dim=1)
    assert temporal_slot_set_consistency(slots).item() < 1e-5


def test_temporal_slot_set_consistency_rejects_bad_shape():
    with pytest.raises(ValueError):
        temporal_slot_set_consistency(torch.randn(2, 4, 8))


def test_cross_view_consistency_is_differentiable_and_pose_aware():
    B, T, S, D, H, W = 1, 2, 2, 8, 8, 8
    slots = torch.randn(B, T, S, D, requires_grad=True)
    masks = torch.zeros(B, T, S, 1, H, W)
    masks[:, :, 0, :, 2:5, 2:5] = 1.0
    masks[:, :, 1, :, 5:7, 5:7] = 1.0
    depth = torch.ones(B, T, 3, H, W) * 2.0
    intrinsics = torch.tensor(
        [[6.0, 0.0, 3.5], [0.0, 6.0, 3.5], [0.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3).expand(B, T, -1, -1).clone()
    # The second camera translates in world coordinates. The function must
    # use pose, rather than comparing image-plane centers directly.
    poses = torch.eye(4).view(1, 1, 4, 4).expand(B, T, -1, -1).clone()
    poses[:, 1, 0, 3] = 0.25

    result = cross_view_spatial_consistency(
        slots, masks, depth, intrinsics, poses, temperature=0.2
    )
    assert set(result) == {
        "total", "world_geometry", "projected_mask", "slot_assignment"
    }
    assert torch.isfinite(result["total"])
    result["total"].backward()
    assert slots.grad is not None
    assert torch.isfinite(slots.grad).all()


def test_sid_cross_view_edit_distance_matches_best_slot_not_slot_index():
    sid_t0 = torch.tensor([[[1, 2], [3, 4]]])
    sid_t1 = torch.tensor([[[3, 4], [1, 2]]])
    sid = torch.stack([sid_t0, sid_t1], dim=1)
    assert float(sid_cross_view_edit_distance(sid)) == pytest.approx(0.0)


def test_gsbs_total_loss_is_scalar_and_differentiable():
    model = ResidualQuantizerEngine(
        num_slots=2,
        slot_dim=32,
        sid_length=3,
        codebook_size=16,
        target_h=16,
        target_w=16,
    )
    batch_data = {
        "frames": {
            "rgb": torch.rand(1, 3, 16, 16),
            "depth": torch.rand(1, 3, 16, 16),
            "normal": torch.rand(1, 3, 16, 16),
        },
        "siglip_features": torch.rand(1, 768, 16, 16),
    }

    outputs = model(
        rgb_img=batch_data["frames"]["rgb"],
        pi3_depth=batch_data["frames"]["depth"],
        pi3_normal=batch_data["frames"]["normal"],
        siglip_features=batch_data["siglip_features"],
    )
    loss_dict = compute_gsbs_total_loss(outputs, batch_data)

    assert loss_dict["total_loss"].ndim == 0
    assert torch.isfinite(loss_dict["total_loss"])
    loss_dict["total_loss"].backward()


def test_loss_uses_softmax_masks_and_depth_valid_mask():
    model = ResidualQuantizerEngine(num_slots=2, slot_dim=16, sid_length=2,
                                    codebook_size=8, target_h=8, target_w=8)
    batch_data = {
        "frames": {
            "rgb": torch.rand(2, 3, 8, 8),
            "depth": torch.ones(2, 3, 8, 8),
            "normal": torch.nn.functional.normalize(torch.randn(2, 3, 8, 8), dim=1),
            "depth_valid_mask": torch.ones(2, 1, 8, 8, dtype=torch.bool),
        },
        "siglip_features": torch.randn(2, 768, 8, 8),
    }
    outputs = model(batch_data["frames"]["rgb"], batch_data["frames"]["depth"],
                    batch_data["frames"]["normal"], batch_data["siglip_features"])
    result = compute_gsbs_total_loss(outputs, batch_data)
    assert torch.allclose(result["recon_masks"].sum(dim=1), torch.ones(2, 1, 8, 8), atol=1e-5)
    assert 0.99 <= float(result["depth_valid_fraction"]) <= 1.0
    batch_data["frames"]["depth_valid_mask"][:, :, :2] = False
    result = compute_gsbs_total_loss(outputs, batch_data)
    assert torch.isfinite(result["total_loss"])


def test_loss_rejects_incompatible_shapes():
    model = ResidualQuantizerEngine(num_slots=2, slot_dim=16, sid_length=2,
                                    codebook_size=8, target_h=8, target_w=8)
    rgb = torch.rand(1, 3, 8, 8)
    outputs = model(rgb, torch.rand(1, 3, 8, 8), torch.rand(1, 3, 8, 8), torch.rand(1, 768, 8, 8))
    batch = {"frames": {"rgb": rgb, "depth": torch.rand(1, 3, 4, 4), "normal": torch.rand(1, 3, 8, 8)},
             "siglip_features": torch.rand(1, 768, 8, 8)}
    with pytest.raises(ValueError):
        compute_gsbs_total_loss(outputs, batch)
