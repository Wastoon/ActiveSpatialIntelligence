import types

import torch

import scripts.run_stage1_pretrain as stage1


def test_compute_reconstruction_metrics_and_wandb_media_contract(monkeypatch):
    logged = []

    fake_wandb = types.SimpleNamespace(
        run=object(),
        Image=lambda data, caption=None: {"data": data, "shape": data.shape, "caption": caption},
        log=lambda data, step=None: logged.append((data, step)),
    )
    monkeypatch.setattr(stage1, "wandb", fake_wandb)

    args = types.SimpleNamespace(log_media_samples=1)
    batch_data = {
        "frames": {
            "rgb": torch.rand(1, 3, 8, 8),
            "depth": torch.rand(1, 3, 8, 8),
            "normal": torch.rand(1, 3, 8, 8),
        },
        "siglip_features": torch.rand(1, 768, 8, 8),
    }
    outputs = {
        "recon_rgb": torch.rand(1, 2, 3, 8, 8),
        "recon_pi3_depth": torch.rand(1, 2, 3, 8, 8),
        "recon_pi3_normal": torch.rand(1, 2, 3, 8, 8),
        "sid_tokens": torch.randint(0, 16, (1, 2, 4)),
    }
    loss_dict = {"recon_masks": torch.softmax(torch.rand(1, 2, 1, 8, 8), dim=1)}

    metrics = stage1.compute_reconstruction_metrics(outputs, batch_data, loss_dict, codebook_size=16)
    assert {
        "rgb_mae",
        "rgb_mse",
        "rgb_psnr",
        "rgb_high_frequency_l1",
        "rgb_gradient_l1",
        "depth_mae",
        "normal_cosine",
        "mask_entropy",
        "sid_unique_tokens",
        "sid_code_usage_fraction",
        "slot_pairwise_mask_overlap",
    }.issubset(metrics)

    assert stage1._image_array(batch_data["frames"]["rgb"][0], "rgb").dtype.name == "uint8"
    assert stage1._image_array(batch_data["frames"]["depth"][0], "depth").max() > 1
    assert stage1._image_array(batch_data["frames"]["normal"][0], "normal").max() > 1

    stage1.log_reconstruction_media("smoke/media", batch_data, outputs, loss_dict, step=7, args=args)

    assert len(logged) == 1
    assert logged[0][1] == 7
    media = logged[0][0]
    assert {
        "smoke/media/input_depth",
        "smoke/media/input_normal",
        "smoke/media/input_rgb",
        "smoke/media/input_siglip_feature_norm",
        "smoke/media/recon_depth",
        "smoke/media/recon_normal",
        "smoke/media/recon_rgb",
        "smoke/media/slot_assignment",
    }.issubset(media)

    for slot_idx in range(2):
        slot_prefix = f"smoke/media/slot_{slot_idx}"
        assert {
            f"{slot_prefix}/mask",
            f"{slot_prefix}/rgb",
            f"{slot_prefix}/depth",
            f"{slot_prefix}/normal",
            f"{slot_prefix}/masked_rgb",
            f"{slot_prefix}/masked_depth",
            f"{slot_prefix}/masked_normal",
        }.issubset(media)
        for field in ("mask", "rgb", "depth", "normal", "masked_rgb", "masked_depth", "masked_normal"):
            assert len(media[f"{slot_prefix}/{field}"]) == 1
            assert media[f"{slot_prefix}/{field}"][0]["shape"] == (8, 8, 3)
