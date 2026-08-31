import torch
import pytest

from models.rvq_engine import ResidualQuantizerEngine


def test_rvq_engine_forward_contract():
    model = ResidualQuantizerEngine(
        num_slots=3,
        slot_dim=32,
        sid_length=4,
        codebook_size=16,
        target_h=16,
        target_w=16,
    )
    batch = {
        "rgb": torch.rand(2, 3, 16, 16),
        "depth": torch.rand(2, 3, 16, 16),
        "normal": torch.rand(2, 3, 16, 16),
        "siglip": torch.rand(2, 768, 16, 16),
    }

    out = model(
        rgb_img=batch["rgb"],
        pi3_depth=batch["depth"],
        pi3_normal=batch["normal"],
        siglip_features=batch["siglip"],
    )

    assert out["sid_tokens"].shape == (2, 3, 4)
    assert out["recon_rgb"].shape == (2, 3, 3, 16, 16)
    assert out["recon_masks"].shape == (2, 3, 1, 16, 16)
    assert out["recon_pi3_depth"].shape == (2, 3, 3, 16, 16)
    assert out["recon_pi3_normal"].shape == (2, 3, 3, 16, 16)
    assert out["commitment_loss"].ndim == 0


def test_rvq_engine_range_determinism_and_temperature_checks():
    torch.manual_seed(0)
    model = ResidualQuantizerEngine(
        num_slots=2, slot_dim=16, sid_length=2, codebook_size=8, target_h=16, target_w=16
    )
    batch = [torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16),
             torch.randn(1, 3, 16, 16), torch.randn(1, 768, 16, 16)]
    model.train()
    first = model(*batch)
    second = model(*batch)
    assert torch.allclose(first["recon_rgb"], second["recon_rgb"])
    assert float(first["recon_rgb"].min()) >= 0.0
    assert float(first["recon_rgb"].max()) <= 1.0
    assert torch.allclose(first["recon_pi3_normal"].norm(dim=2), torch.ones(1, 2, 16, 16), atol=1e-4)
    with pytest.raises(ValueError):
        model(*batch, temperature=0.0)


def test_rvq_engine_sequence_carries_slots():
    model = ResidualQuantizerEngine(
        num_slots=3, slot_dim=16, sid_length=2, codebook_size=8,
        target_h=16, target_w=16, decoder_pixel_feature_dim=0,
    )
    rgb = torch.rand(1, 2, 3, 16, 16)
    depth = torch.rand(1, 2, 3, 16, 16)
    normal = torch.rand(1, 2, 3, 16, 16)
    siglip = torch.rand(1, 2, 768, 16, 16)
    outputs = model.forward_sequence(rgb, depth, normal, siglip)
    assert outputs["object_slots"].shape == (1, 2, 3, 16)
    assert outputs["recon_rgb"].shape == (1, 2, 3, 3, 16, 16)
    assert outputs["commitment_loss"].ndim == 0
