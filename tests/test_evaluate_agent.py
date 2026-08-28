import h5py
import numpy as np

from scripts.evaluate_agent import inspect_h5


def test_evaluate_agent_computes_optional_metrics(tmp_path):
    h5_path = tmp_path / "eval_episode.h5"
    with h5py.File(h5_path, "w") as f:
        frames = f.create_group("frames")
        frames.create_dataset("rgb", data=np.zeros((2, 3, 8, 8), dtype=np.float32))
        frames.create_dataset("depth", data=np.ones((2, 1, 8, 8), dtype=np.float32))
        frames.create_dataset("normal", data=np.zeros((2, 3, 8, 8), dtype=np.float32))
        f.create_dataset("siglip_features", data=np.zeros((2, 768, 2, 2), dtype=np.float32))
        f.create_dataset("ego_motion", data=np.stack([np.eye(4, dtype=np.float32) for _ in range(2)]))

        gt = f.create_group("gt_instances_evaluation_only")
        gt.create_dataset("3d_bboxes", data=np.zeros((2, 1, 6), dtype=np.float32))

        pred = f.create_group("pred_instances")
        pred.create_dataset("3d_bboxes", data=np.ones((2, 1, 6), dtype=np.float32) * 0.5)
        pred.create_dataset(
            "sid_tokens",
            data=np.array([[[1, 2, 3, 4, 5, 6]], [[1, 2, 9, 4, 5, 6]]], dtype=np.int64),
        )

    report = inspect_h5(str(h5_path))
    assert report["missing"] == []
    assert report["bbox_mae"] == 0.5
    assert np.isclose(report["sid_edit_change_rate"], 1.0 / 6.0)
