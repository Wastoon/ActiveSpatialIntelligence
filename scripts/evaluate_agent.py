import argparse
import os
import sys

import h5py
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


REQUIRED_DATASETS = (
    "frames/rgb",
    "frames/depth",
    "frames/normal",
    "siglip_features",
    "ego_motion",
)


def _first_existing(root, paths):
    for path in paths:
        if path in root:
            return root[path][()]
    return None


def _compute_bbox_mae(pred_bboxes, gt_bboxes):
    if pred_bboxes is None or gt_bboxes is None:
        return None
    pred = np.asarray(pred_bboxes, dtype=np.float32)
    gt = np.asarray(gt_bboxes, dtype=np.float32)
    if pred.size == 0 or gt.size == 0:
        return None

    common_shape = tuple(min(a, b) for a, b in zip(pred.shape, gt.shape))
    if len(common_shape) < 3 or common_shape[-1] < 6:
        return None
    pred_slice = pred[:common_shape[0], :common_shape[1], :6]
    gt_slice = gt[:common_shape[0], :common_shape[1], :6]
    return float(np.mean(np.abs(pred_slice - gt_slice)))


def _compute_sid_stability(sid_tokens):
    if sid_tokens is None:
        return None
    sid = np.asarray(sid_tokens)
    if sid.ndim != 3 or sid.shape[0] < 2:
        return None
    changes = sid[1:] != sid[:-1]
    return float(np.mean(changes))


def _shape_or_none(value):
    return None if value is None else tuple(value.shape)


def iter_h5_files(path):
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.endswith(".h5"):
                yield os.path.join(path, name)
    else:
        yield path


def inspect_h5(path):
    with h5py.File(path, "r") as f:
        missing = [key for key in REQUIRED_DATASETS if key not in f]
        shapes = {
            key: tuple(f[key].shape)
            for key in REQUIRED_DATASETS
            if key in f
        }
        report = {
            "path": path,
            "episode_id": f.attrs.get("episode_id", os.path.splitext(os.path.basename(path))[0]),
            "schema_version": f.attrs.get("schema_version", "unknown"),
            "missing": missing,
            "shapes": shapes,
            "has_cam_intrinsics": "cam_intrinsics" in f,
            "has_robot_action": "robot_action" in f,
            "has_eval_gt": "gt_instances_evaluation_only" in f,
            "pred_bboxes_shape": None,
            "gt_bboxes_shape": None,
            "sid_tokens_shape": None,
            "bbox_mae": None,
            "sid_edit_change_rate": None,
        }

        gt_bboxes = _first_existing(
            f,
            (
                "gt_instances_evaluation_only/3d_bboxes",
                "gt_instances/3d_bboxes",
            ),
        )
        pred_bboxes = _first_existing(
            f,
            (
                "pred_instances/3d_bboxes",
                "memory/pred_3d_bboxes",
                "pred_3d_bboxes",
            ),
        )
        sid_tokens = _first_existing(
            f,
            (
                "pred_instances/sid_tokens",
                "memory/sid_tokens",
                "sid_tokens",
            ),
        )
        report["gt_bboxes_shape"] = _shape_or_none(gt_bboxes)
        report["pred_bboxes_shape"] = _shape_or_none(pred_bboxes)
        report["sid_tokens_shape"] = _shape_or_none(sid_tokens)
        report["bbox_mae"] = _compute_bbox_mae(pred_bboxes, gt_bboxes)
        report["sid_edit_change_rate"] = _compute_sid_stability(sid_tokens)
        return report


def main():
    parser = argparse.ArgumentParser(
        description="Audit GSBS-Agent HDF5 assets before running scientific evaluation."
    )
    parser.add_argument("--h5_path", required=True, help="HDF5 file or directory to inspect")
    args = parser.parse_args()

    reports = [inspect_h5(path) for path in iter_h5_files(args.h5_path)]
    if not reports:
        raise SystemExit(f"No .h5 files found under {args.h5_path}")

    failed = False
    bbox_maes = []
    sid_rates = []
    for report in reports:
        print(f"episode={report['episode_id']} file={report['path']}")
        print(f"  schema_version={report['schema_version']}")
        print(f"  shapes={report['shapes']}")
        print(
            "  optional="
            f"cam_intrinsics:{report['has_cam_intrinsics']} "
            f"robot_action:{report['has_robot_action']} "
            f"eval_gt:{report['has_eval_gt']}"
        )
        print(
            "  eval_inputs="
            f"gt_bboxes:{report['gt_bboxes_shape']} "
            f"pred_bboxes:{report['pred_bboxes_shape']} "
            f"sid_tokens:{report['sid_tokens_shape']}"
        )
        if report["bbox_mae"] is not None:
            bbox_maes.append(report["bbox_mae"])
            print(f"  bbox_mae={report['bbox_mae']:.6f}")
        if report["sid_edit_change_rate"] is not None:
            sid_rates.append(report["sid_edit_change_rate"])
            print(f"  sid_edit_change_rate={report['sid_edit_change_rate']:.6f}")
        if report["missing"]:
            failed = True
            print(f"  missing={report['missing']}")

    if failed:
        raise SystemExit(1)

    print(f"audited_episodes={len(reports)}")
    if bbox_maes:
        print(f"mean_bbox_mae={float(np.mean(bbox_maes)):.6f}")
    else:
        print("mean_bbox_mae=not_available (requires GT and predicted 3D boxes)")
    if sid_rates:
        print(f"mean_sid_edit_change_rate={float(np.mean(sid_rates)):.6f}")
    else:
        print("mean_sid_edit_change_rate=not_available (requires temporal SID tokens)")
    print("task_success=not_available (requires an environment rollout log)")


if __name__ == "__main__":
    main()
