import csv
import json

import numpy as np
import pytest

from data_pipeline.process_adt import (
    _align_frame_stack_to_timestamps,
    _load_2d_gt,
    _load_3d_gt,
    _load_intrinsics,
    _load_adt_depth,
    _load_trajectory,
    _normalize_depth_units,
    _rotate_intrinsics,
    _rotate_xyxy_box,
    _sample_box_boundary,
    _bbox_geometry_valid,
)


def test_depth_alignment_rejects_non_overlapping_prefix_but_accepts_overlap():
    # The ADT RGB/depth VRS files can have a multi-second start offset.  A
    # nearest-timestamp join must reject RGB frames before depth starts, while
    # accepting a frame in the actual common interval.
    stack = np.asarray([[[[7.0]]], [[[9.0]]]], dtype=np.float32)
    aligned, details = _align_frame_stack_to_timestamps(
        stack,
        [10_000_000_000, 10_033_000_000],
        np.asarray([9_000_000_000, 10_015_000_000], dtype=np.int64),
        max_delta_ns=50_000_000,
        return_details=True,
    )
    assert details["valid"].tolist() == [False, True]
    assert aligned.reshape(-1).tolist() == [0.0, 7.0]


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_load_trajectory_uses_tracking_timestamp_when_utc_missing(tmp_path):
    _write_csv(
        tmp_path / "aria_trajectory.csv",
        [
            "tracking_timestamp_us",
            "utc_timestamp_ns",
            "tx_world_device",
            "ty_world_device",
            "tz_world_device",
            "qx_world_device",
            "qy_world_device",
            "qz_world_device",
            "qw_world_device",
            "quality_score",
        ],
        [
            {
                "tracking_timestamp_us": "20",
                "utc_timestamp_ns": "-1",
                "tx_world_device": "1",
                "ty_world_device": "2",
                "tz_world_device": "3",
                "qx_world_device": "0",
                "qy_world_device": "0",
                "qz_world_device": "0",
                "qw_world_device": "1",
                "quality_score": "0.8",
            },
            {
                "tracking_timestamp_us": "10",
                "utc_timestamp_ns": "-1",
                "tx_world_device": "4",
                "ty_world_device": "5",
                "tz_world_device": "6",
                "qx_world_device": "0",
                "qy_world_device": "0",
                "qz_world_device": "0",
                "qw_world_device": "1",
                "quality_score": "0.9",
            },
        ],
    )

    trajectory = _load_trajectory(tmp_path)

    assert trajectory["path"] == "aria_trajectory.csv"
    assert trajectory["timestamps_ns"].tolist() == [10000, 20000]
    assert trajectory["poses"][0, :3, 3].tolist() == [4.0, 5.0, 6.0]
    assert trajectory["quality_scores"].tolist() == pytest.approx([0.9, 0.8])


def test_load_3d_gt_combines_local_bbox_with_timestamped_world_pose(tmp_path):
    (tmp_path / "instances.json").write_text(
        json.dumps(
            {
                "obj_a": {
                    "instance_name": "Cup_1",
                    "prototype_name": "Cup",
                    "category": "cup",
                }
            }
        )
    )
    _write_csv(
        tmp_path / "3d_bounding_box.csv",
        [
            "object_uid",
            "timestamp[ns]",
            "p_local_obj_xmin[m]",
            "p_local_obj_xmax[m]",
            "p_local_obj_ymin[m]",
            "p_local_obj_ymax[m]",
            "p_local_obj_zmin[m]",
            "p_local_obj_zmax[m]",
        ],
        [
            {
                "object_uid": "obj_a",
                "timestamp[ns]": "-1",
                "p_local_obj_xmin[m]": "-1",
                "p_local_obj_xmax[m]": "1",
                "p_local_obj_ymin[m]": "0",
                "p_local_obj_ymax[m]": "2",
                "p_local_obj_zmin[m]": "0",
                "p_local_obj_zmax[m]": "4",
            }
        ],
    )
    _write_csv(
        tmp_path / "scene_objects.csv",
        [
            "object_uid",
            "timestamp[ns]",
            "t_wo_x[m]",
            "t_wo_y[m]",
            "t_wo_z[m]",
            "q_wo_w",
            "q_wo_x",
            "q_wo_y",
            "q_wo_z",
        ],
        [
            {
                "object_uid": "obj_a",
                "timestamp[ns]": "1000",
                "t_wo_x[m]": "10",
                "t_wo_y[m]": "0",
                "t_wo_z[m]": "0",
                "q_wo_w": "1",
                "q_wo_x": "0",
                "q_wo_y": "0",
                "q_wo_z": "0",
            },
            {
                "object_uid": "obj_a",
                "timestamp[ns]": "5000",
                "t_wo_x[m]": "20",
                "t_wo_y[m]": "0",
                "t_wo_z[m]": "0",
                "q_wo_w": "1",
                "q_wo_x": "0",
                "q_wo_y": "0",
                "q_wo_z": "0",
            },
        ],
    )

    gt = _load_3d_gt(tmp_path, np.asarray([900, 4900], dtype=np.int64))

    assert gt["object_uids"] == ["obj_a"]
    assert gt["text_labels"] == ["cup"]
    assert gt["instance_names"] == ["Cup_1"]
    assert gt["3d_bbox_valid"].tolist() == [[True], [True]]
    np.testing.assert_allclose(gt["3d_bboxes"][0, 0], [10.0, 1.0, 2.0, 2.0, 2.0, 4.0])
    np.testing.assert_allclose(gt["3d_bboxes"][1, 0], [20.0, 1.0, 2.0, 2.0, 2.0, 4.0])


def test_load_2d_gt_aligns_nearest_timestamp_and_scales_to_target(tmp_path):
    _write_csv(
        tmp_path / "2d_bounding_box.csv",
        [
            "stream_id",
            "object_uid",
            "timestamp[ns]",
            "x_min[pixel]",
            "x_max[pixel]",
            "y_min[pixel]",
            "y_max[pixel]",
            "visibility_ratio[%]",
        ],
        [
            {
                "stream_id": "214-1",
                "object_uid": "obj_a",
                "timestamp[ns]": "1000",
                "x_min[pixel]": "10",
                "x_max[pixel]": "30",
                "y_min[pixel]": "20",
                "y_max[pixel]": "60",
                "visibility_ratio[%]": "0.5",
            },
            {
                "stream_id": "1201-1",
                "object_uid": "obj_a",
                "timestamp[ns]": "1000",
                "x_min[pixel]": "100",
                "x_max[pixel]": "120",
                "y_min[pixel]": "100",
                "y_max[pixel]": "120",
                "visibility_ratio[%]": "1.0",
            }
        ],
    )

    boxes, resized, valid = _load_2d_gt(
        tmp_path,
        np.asarray([1100], dtype=np.int64),
        ["obj_a"],
        original_hw=(100, 200),
        target_size=50,
        stream_id="214-1",
    )

    np.testing.assert_allclose(boxes[0, 0], [10, 20, 30, 60, 0.5])
    np.testing.assert_allclose(resized[0, 0], [2.5, 10, 7.5, 30, 0.5])
    assert valid.tolist() == [[True]]


def test_depth_unit_normalization_and_timestamp_alignment():
    depth_mm = np.asarray([[[[1000.0]]], [[[2000.0]]]], dtype=np.float32)
    normalized, source = _normalize_depth_units(depth_mm, "auto")
    np.testing.assert_allclose(normalized.reshape(-1), [1.0, 2.0])
    assert source == "auto_millimeters_to_meters"

    stack = np.asarray([[[[1]]], [[[2]]], [[[3]]]], dtype=np.float32)
    aligned = _align_frame_stack_to_timestamps(
        stack,
        [100, 200, 300],
        np.asarray([90, 260], dtype=np.int64),
    )
    assert aligned.reshape(-1).tolist() == [1.0, 3.0]


def test_load_intrinsics_reads_projectaria_online_calibration(tmp_path):
    calibration_dir = tmp_path / "mps" / "slam"
    calibration_dir.mkdir(parents=True)
    record = {
        "utc_timestamp_ns": -1,
        "tracking_timestamp_us": 2,
        "CameraCalibrations": [
            {
                "Label": "camera-rgb",
                "Projection": {"Params": [1000.0, 800.0, 600.0]},
            }
        ],
    }
    (calibration_dir / "online_calibration.jsonl").write_text(json.dumps(record) + "\n")

    intrinsics, source = _load_intrinsics(
        tmp_path,
        np.asarray([1900], dtype=np.int64),
        "camera-rgb",
        original_hw=(1200, 1600),
        target_size=400,
    )

    assert source == "mps/slam/online_calibration.jsonl"
    np.testing.assert_allclose(
        intrinsics[0],
        [[250.0, 0.0, 200.0], [0.0, 333.333333, 200.0], [0.0, 0.0, 1.0]],
        rtol=1e-5,
    )


def test_load_intrinsics_preserves_projection_model_and_marks_k_approximate(tmp_path):
    calibration_dir = tmp_path / "mps" / "slam"
    calibration_dir.mkdir(parents=True)
    record = {
        "utc_timestamp_ns": 1000,
        "CameraCalibrations": [
            {
                "Label": "camera-rgb",
                "Projection": {"Model": "Fisheye624", "Params": [1000.0, 800.0, 600.0, 0.1, -0.02, 0.003]},
            }
        ],
    }
    (calibration_dir / "online_calibration.jsonl").write_text(json.dumps(record) + "\n")

    intrinsics, source, details = _load_intrinsics(
        tmp_path, np.asarray([1000], dtype=np.int64), "camera-rgb", (1200, 1600), 400, return_details=True
    )

    assert source == "mps/slam/online_calibration.jsonl"
    assert details["projection_model"] == "Fisheye624"
    assert details["projection_params"] == [1000.0, 800.0, 600.0, 0.1, -0.02, 0.003]
    assert details["distortion_preserved"] is True
    assert details["intrinsics_quality"] == "approximate_pinhole"
    assert details["canonical_undistort_applied"] is False
    assert intrinsics.shape == (1, 3, 3)


def test_timestamp_alignment_marks_large_delta_invalid():
    stack = np.asarray([[[[1.0]]], [[[2.0]]]], dtype=np.float32)
    aligned, details = _align_frame_stack_to_timestamps(
        stack, [100, 200], np.asarray([100, 1000], dtype=np.int64), max_delta_ns=50, return_details=True
    )

    assert details["valid"].tolist() == [True, False]
    assert details["delta_ns"].tolist() == [0, 800]
    assert aligned.reshape(-1).tolist() == [1.0, 0.0]


def test_adt_depth_requires_explicit_vrs_stream_label(tmp_path):
    (tmp_path / "depth_images.vrs").write_bytes(b"placeholder")

    class Args:
        depth_stream_label = ""
        adt_depth_unit = "auto"
        max_time_delta_ms = 50.0
        target_size = 4
        max_frames = 1
        frame_stride = 1

    with pytest.raises(ValueError, match="depth_stream_label"):
        _load_adt_depth(tmp_path, Args(), np.asarray([1000], dtype=np.int64))


def test_numeric_adt_depth_stream_id_is_supported(monkeypatch):
    from data_pipeline.process_adt import _resolve_stream_id

    class Provider:
        def get_stream_id_from_label(self, label):
            return None

        def get_all_streams(self):
            return []

    stream = _resolve_stream_id(Provider(), "345-1")
    assert str(stream) == "345-1"


def test_clockwise_rotation_transforms_xyxy_bbox_in_pixel_coordinates():
    # For a 224x224 image, clockwise rotation maps (x, y) to (223-y, x).
    box = np.asarray([10.0, 20.0, 40.0, 60.0, 1.0], dtype=np.float32)
    rotated = _rotate_xyxy_box(box, (224, 224), "cw90")
    np.testing.assert_allclose(rotated, [163.0, 10.0, 203.0, 40.0, 1.0])


def test_clockwise_rotation_transforms_canonical_intrinsics():
    K = np.asarray([[100.0, 0.0, 110.0], [0.0, 100.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rotated = _rotate_intrinsics(K, (224, 224), "cw90")
    np.testing.assert_allclose(
        rotated,
        [[100.0, 0.0, 103.0], [0.0, 100.0, 110.0], [0.0, 0.0, 1.0]],
    )


def test_bbox_boundary_sampling_covers_all_four_edges():
    points = _sample_box_boundary(10, 20, 30, 60, step_px=5, min_samples=2)
    assert points.shape[1] == 2
    assert {tuple(point) for point in points} >= {
        (10.0, 20.0), (30.0, 20.0), (10.0, 60.0), (30.0, 60.0)
    }
    assert np.isclose(points[:, 0].min(), 10.0)
    assert np.isclose(points[:, 0].max(), 30.0)
    assert np.isclose(points[:, 1].min(), 20.0)
    assert np.isclose(points[:, 1].max(), 60.0)


def test_bbox_geometry_valid_separates_degenerate_annotations():
    boxes = np.asarray([[[1, 2, 1, 5, 1], [1, 2, 4, 5, 1], [np.nan, 0, 1, 1, 1]]], dtype=np.float32)
    valid = np.asarray([[True, True, True]])
    assert _bbox_geometry_valid(boxes, valid).tolist() == [[False, True, False]]
