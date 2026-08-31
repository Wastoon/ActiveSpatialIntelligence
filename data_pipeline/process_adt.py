import argparse
import csv
import gc
import json
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from PIL import ImageDraw
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPORTED_RGB_DIRS = (
    "rgb",
    "images",
    "frames",
    "video_frames",
    "camera-rgb",
    "camera_rgb",
)

EXPORTED_DEPTH_DIRS = (
    "depth",
    "depth_images",
    "depth_frames",
)

TRAJECTORY_CANDIDATES = (
    "aria_trajectory.csv",
    "mps/slam/closed_loop_trajectory.csv",
    "mps/slam/open_loop_trajectory.csv",
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
DEPTH_EXTENSIONS = IMAGE_EXTENSIONS | {".npy"}
DEPTH_ALIGNMENT_SCHEMA_VERSION = "adt_depth_alignment_v1"
CALIBRATION_SCHEMA_VERSION = "adt_calibration_v1"
ADT_CANONICAL_CALIBRATION_VERSION = "adt_projectaria_linear_rectification_v1"

def parse_args():
    parser = argparse.ArgumentParser(description="Process Aria Digital Twin (ADT) dataset into Unified HDF5 Schema")
    parser.add_argument("--raw_dir", type=str, required=True, help="Path to raw ADT dataset")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for HDF5 files")
    parser.add_argument("--max_sequences", type=int, default=None, help="Limit number of ADT sequences")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum RGB frames per sequence; default keeps all frames")
    parser.add_argument("--frame_stride", type=int, default=1, help="Frame stride when reading VRS or exported images")
    parser.add_argument("--target_size", type=int, default=224, help="Square RGB size used by Pi3/SigLIP")
    parser.add_argument("--stream_label", type=str, default="camera-rgb", help="Project Aria VRS stream label")
    parser.add_argument("--depth_stream_label", type=str, default="", help="Required for depth_images.vrs; no implicit RGB-stream fallback")
    parser.add_argument("--max_time_delta_ms", type=float, default=50.0, help="Maximum accepted nearest timestamp delta for cross-stream/GT matching")
    parser.add_argument("--prefer_adt_depth", action="store_true", help="Use ADT exported/VRS depth as frames/depth when available")
    parser.add_argument(
        "--undistort_adt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Project Aria's official camera calibration to rectify ADT RGB/depth to a linear canonical camera",
    )
    parser.add_argument(
        "--adt_depth_unit",
        type=str,
        default="auto",
        choices=["auto", "meters", "millimeters"],
        help="Unit conversion for ADT depth assets when --prefer_adt_depth is used",
    )
    parser.add_argument(
        "--adt_image_rotation",
        type=str,
        default="cw90",
        choices=["none", "cw90", "ccw90"],
        help="Rotate rectified ADT image coordinates for upright visualization; this ADT demo requires cw90",
    )
    parser.add_argument(
        "--bbox_boundary_step_px",
        type=float,
        default=4.0,
        help="Raw-image sampling interval used to transform fisheye bbox boundaries",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip output files that already exist")
    parser.add_argument(
        "--feature_batch_size", type=int, default=4,
        help="Number of frames per Pi3/SigLIP inference chunk for long ADT sequences",
    )
    parser.add_argument("--dry_run_schema", action="store_true", help="Inspect sequence files and GT counts without extracting features")
    parser.add_argument(
        "--skip_learned_features",
        action="store_true",
        help="Skip Pi3/SigLIP inference and write rectified RGB/depth/GT for fast data validation",
    )
    parser.add_argument(
        "--save_debug_results",
        action="store_true",
        help="Save rectified RGB/depth/normal, 2D-box overlays, and camera/world PLY point clouds",
    )
    parser.add_argument(
        "--debug_out_dir",
        type=str,
        default="",
        help="Directory for per-sequence debug images and point clouds; defaults to OUT_DIR/debug",
    )
    parser.add_argument(
        "--debug_max_frames",
        type=int,
        default=None,
        help="Limit the number of frames exported by --save_debug_results",
    )
    return parser.parse_args()


def _validate_target_size(target_size):
    if target_size % 14 != 0:
        raise ValueError(
            f"target_size={target_size} is incompatible with Pi3/DINO patch size 14. "
            "Use a multiple of 14, e.g. 70, 140, or 224."
        )


def _is_complete_h5(path):
    """Return whether an ADT output has the complete training/evaluation schema."""
    required = {
        "frames/rgb", "frames/depth", "frames/normal",
        "frames/point_cloud", "frames/depth_valid_mask",
        "camera_pose_world", "cam_intrinsics", "siglip_features",
        "gt_instances_evaluation_only/3d_bboxes",
        "gt_instances_evaluation_only/2d_bboxes_rectified_xyxy_visibility",
    }
    try:
        with h5py.File(path, "r") as handle:
            return all(key in handle for key in required) and bool(
                handle.attrs.get("canonical_undistort_applied", False)
            )
    except (OSError, ValueError):
        return False


def _sequence_dirs(raw_dir):
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"ADT raw_dir does not exist: {raw_dir}")
    if (root / "metadata.json").exists() or (root / "video.vrs").exists():
        return [root]
    return sorted(
        path for path in root.iterdir()
        if path.is_dir() and ((path / "metadata.json").exists() or (path / "video.vrs").exists())
    )


def _read_csv_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _safe_int(row, key, default=-1):
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return int(default)


def _quat_xyzw_to_matrix(qx, qy, qz, qw):
    quat = np.asarray([qx, qy, qz, qw], dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float32)
    x, y, z, w = quat / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _pose_matrix(tx, ty, tz, qx, qy, qz, qw):
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = _quat_xyzw_to_matrix(qx, qy, qz, qw)
    pose[:3, 3] = np.asarray([tx, ty, tz], dtype=np.float32)
    return pose


def _load_json(path):
    if not path.exists():
        return {}
    with path.open() as f:
        return json.load(f)


def _load_trajectory(seq_path):
    for rel_path in TRAJECTORY_CANDIDATES:
        rows = _read_csv_rows(seq_path / rel_path)
        if not rows:
            continue
        timestamps = []
        poses = []
        quality_scores = []
        for row in rows:
            tracking_us = _safe_int(row, "tracking_timestamp_us")
            timestamp_ns = _safe_int(row, "utc_timestamp_ns")
            if timestamp_ns < 0 and tracking_us >= 0:
                timestamp_ns = tracking_us * 1000
            if timestamp_ns < 0:
                continue
            timestamps.append(timestamp_ns)
            poses.append(
                _pose_matrix(
                    _safe_float(row, "tx_world_device"),
                    _safe_float(row, "ty_world_device"),
                    _safe_float(row, "tz_world_device"),
                    _safe_float(row, "qx_world_device"),
                    _safe_float(row, "qy_world_device"),
                    _safe_float(row, "qz_world_device"),
                    _safe_float(row, "qw_world_device", 1.0),
                )
            )
            quality_scores.append(_safe_float(row, "quality_score", 1.0))
        if timestamps:
            order = np.argsort(timestamps)
            return {
                "path": rel_path,
                "timestamps_ns": np.asarray(timestamps, dtype=np.int64)[order],
                "poses": np.stack(poses, axis=0)[order],
                "quality_scores": np.asarray(quality_scores, dtype=np.float32)[order],
            }
    raise FileNotFoundError(f"No usable ADT trajectory CSV found under {seq_path}")


def _nearest_indices(query_timestamps, reference_timestamps):
    if len(query_timestamps) == 0 or len(reference_timestamps) == 0:
        return np.asarray([], dtype=np.int64)
    indices = np.searchsorted(reference_timestamps, query_timestamps)
    indices = np.clip(indices, 0, len(reference_timestamps) - 1)
    previous = np.clip(indices - 1, 0, len(reference_timestamps) - 1)
    choose_previous = (
        np.abs(reference_timestamps[previous] - query_timestamps)
        < np.abs(reference_timestamps[indices] - query_timestamps)
    )
    return np.where(choose_previous, previous, indices).astype(np.int64)


def _nearest_indices_with_delta(query_timestamps, reference_timestamps):
    indices = _nearest_indices(query_timestamps, reference_timestamps)
    if len(indices) == 0:
        return indices, np.full((len(query_timestamps),), np.iinfo(np.int64).max, dtype=np.int64)
    return indices, np.abs(np.asarray(reference_timestamps, dtype=np.int64)[indices] - np.asarray(query_timestamps, dtype=np.int64))


def _load_object_poses(seq_path):
    rows = _read_csv_rows(seq_path / "scene_objects.csv")
    by_object = {}
    for row in rows:
        uid = str(row.get("object_uid", ""))
        if not uid:
            continue
        timestamp_ns = _safe_int(row, "timestamp[ns]")
        pose = _pose_matrix(
            _safe_float(row, "t_wo_x[m]"),
            _safe_float(row, "t_wo_y[m]"),
            _safe_float(row, "t_wo_z[m]"),
            _safe_float(row, "q_wo_x"),
            _safe_float(row, "q_wo_y"),
            _safe_float(row, "q_wo_z"),
            _safe_float(row, "q_wo_w", 1.0),
        )
        by_object.setdefault(uid, []).append((timestamp_ns, pose))
    for entries in by_object.values():
        entries.sort(key=lambda item: item[0])
    return by_object


def _bbox_size_and_center(row):
    mins = np.asarray(
        [
            _safe_float(row, "p_local_obj_xmin[m]"),
            _safe_float(row, "p_local_obj_ymin[m]"),
            _safe_float(row, "p_local_obj_zmin[m]"),
        ],
        dtype=np.float32,
    )
    maxs = np.asarray(
        [
            _safe_float(row, "p_local_obj_xmax[m]"),
            _safe_float(row, "p_local_obj_ymax[m]"),
            _safe_float(row, "p_local_obj_zmax[m]"),
        ],
        dtype=np.float32,
    )
    return (mins + maxs) * 0.5, np.maximum(maxs - mins, 0.0)


def _select_timestamped_value(entries, timestamp_ns):
    if not entries:
        return None
    timed_entries = [(ts, value) for ts, value in entries if ts >= 0]
    if not timed_entries:
        return entries[0][1]
    timestamps = np.asarray([ts for ts, _value in timed_entries], dtype=np.int64)
    idx = int(_nearest_indices(np.asarray([timestamp_ns], dtype=np.int64), timestamps)[0])
    return timed_entries[idx][1]


def _select_pose_for_time(entries, timestamp_ns):
    return _select_timestamped_value(entries, timestamp_ns)


def _load_3d_gt(seq_path, frame_timestamps_ns):
    rows = _read_csv_rows(seq_path / "3d_bounding_box.csv")
    instances = {str(k): v for k, v in _load_json(seq_path / "instances.json").items()}
    object_poses = _load_object_poses(seq_path)
    object_uids = sorted({str(row.get("object_uid", "")) for row in rows if row.get("object_uid", "")})
    boxes_by_object = {}
    for row in rows:
        uid = str(row.get("object_uid", ""))
        timestamp_ns = _safe_int(row, "timestamp[ns]")
        if uid:
            boxes_by_object.setdefault(uid, []).append((timestamp_ns, row))
    for entries in boxes_by_object.values():
        entries.sort(key=lambda item: item[0])

    num_frames = len(frame_timestamps_ns)
    num_objects = len(object_uids)
    bboxes = np.full((num_frames, num_objects, 6), np.nan, dtype=np.float32)
    valid = np.zeros((num_frames, num_objects), dtype=np.bool_)
    object_pose_mats = np.full((num_frames, num_objects, 4, 4), np.nan, dtype=np.float32)
    labels = []
    instance_names = []

    for obj_idx, uid in enumerate(object_uids):
        info = instances.get(uid, {})
        labels.append(str(info.get("category") or info.get("prototype_name") or info.get("instance_name") or uid))
        instance_names.append(str(info.get("instance_name") or uid))
        for frame_idx, timestamp_ns in enumerate(frame_timestamps_ns):
            pose = _select_pose_for_time(object_poses.get(uid, []), int(timestamp_ns))
            box_row = _select_timestamped_value(boxes_by_object.get(uid, []), int(timestamp_ns))
            if pose is None or box_row is None:
                continue
            local_center, size = _bbox_size_and_center(box_row)
            center_world = pose[:3, :3] @ local_center + pose[:3, 3]
            bboxes[frame_idx, obj_idx, :3] = center_world
            bboxes[frame_idx, obj_idx, 3:] = size
            object_pose_mats[frame_idx, obj_idx] = pose
            valid[frame_idx, obj_idx] = True

    return {
        "object_uids": object_uids,
        "text_labels": labels,
        "instance_names": instance_names,
        "3d_bboxes": bboxes,
        "3d_bbox_valid": valid,
        "object_poses_world": object_pose_mats,
    }


def _load_2d_gt(
    seq_path, frame_timestamps_ns, object_uids, original_hw, target_size,
    stream_id=None, src_calibration=None, dst_calibration=None, image_rotation="none",
    boundary_step_px=4.0,
):
    rows = _read_csv_rows(seq_path / "2d_bounding_box.csv")
    if stream_id:
        rows = [row for row in rows if str(row.get("stream_id", "")) == stream_id]
    by_time = {}
    for row in rows:
        timestamp_ns = _safe_int(row, "timestamp[ns]")
        by_time.setdefault(timestamp_ns, []).append(row)

    object_index = {uid: idx for idx, uid in enumerate(object_uids)}
    boxes = np.full((len(frame_timestamps_ns), len(object_uids), 5), np.nan, dtype=np.float32)
    valid = np.zeros((len(frame_timestamps_ns), len(object_uids)), dtype=np.bool_)
    available_ts = np.asarray(sorted(by_time), dtype=np.int64)
    if len(available_ts) == 0:
        return boxes, boxes.copy(), valid

    orig_h, orig_w = original_hw
    scale_x = float(target_size) / float(orig_w)
    scale_y = float(target_size) / float(orig_h)
    nearest = _nearest_indices(np.asarray(frame_timestamps_ns, dtype=np.int64), available_ts)
    for frame_idx, bbox_time_idx in enumerate(nearest):
        timestamp = int(available_ts[bbox_time_idx])
        for row in by_time.get(timestamp, []):
            uid = str(row.get("object_uid", ""))
            obj_idx = object_index.get(uid)
            if obj_idx is None:
                continue
            original = np.asarray(
                [
                    _safe_float(row, "x_min[pixel]"),
                    _safe_float(row, "y_min[pixel]"),
                    _safe_float(row, "x_max[pixel]"),
                    _safe_float(row, "y_max[pixel]"),
                    _safe_float(row, "visibility_ratio[%]"),
                ],
                dtype=np.float32,
            )
            boxes[frame_idx, obj_idx] = original
            valid[frame_idx, obj_idx] = True
    resized_boxes = boxes.copy()
    if src_calibration is not None and dst_calibration is not None:
        for frame_idx in range(resized_boxes.shape[0]):
            for object_idx in range(resized_boxes.shape[1]):
                if valid[frame_idx, object_idx]:
                    resized_boxes[frame_idx, object_idx] = _transform_box_between_calibrations(
                        boxes[frame_idx, object_idx], src_calibration, dst_calibration,
                        boundary_step_px=boundary_step_px,
                    )
    else:
        resized_boxes[..., [0, 2]] *= scale_x
        resized_boxes[..., [1, 3]] *= scale_y
    if image_rotation != "none":
        for frame_idx in range(resized_boxes.shape[0]):
            for object_idx in range(resized_boxes.shape[1]):
                if valid[frame_idx, object_idx]:
                    resized_boxes[frame_idx, object_idx] = _rotate_xyxy_box(
                        resized_boxes[frame_idx, object_idx],
                        (target_size, target_size), image_rotation,
                    )
    return boxes, resized_boxes, valid


def _bbox_geometry_valid(boxes, row_valid=None):
    """Flag non-degenerate finite xyxy boxes without discarding raw annotations."""
    boxes = np.asarray(boxes, dtype=np.float32)
    valid = np.isfinite(boxes[..., :4]).all(axis=-1)
    valid &= boxes[..., 2] > boxes[..., 0]
    valid &= boxes[..., 3] > boxes[..., 1]
    if row_valid is not None:
        valid &= np.asarray(row_valid, dtype=np.bool_)
    return valid


def _sample_box_boundary(x0, y0, x1, y1, step_px=4.0, min_samples=16):
    """Sample all four edges of a raw-image bbox, including curved warp extrema."""
    width = max(0.0, float(x1) - float(x0))
    height = max(0.0, float(y1) - float(y0))
    step_px = max(float(step_px), 1e-3)
    nx = max(int(min_samples), int(np.ceil(width / step_px)) + 1)
    ny = max(int(min_samples), int(np.ceil(height / step_px)) + 1)
    xs = np.linspace(float(x0), float(x1), nx, dtype=np.float64)
    ys = np.linspace(float(y0), float(y1), ny, dtype=np.float64)
    return np.concatenate(
        [
            np.stack([xs, np.full_like(xs, y0)], axis=1),
            np.stack([xs, np.full_like(xs, y1)], axis=1),
            np.stack([np.full_like(ys, x0), ys], axis=1),
            np.stack([np.full_like(ys, x1), ys], axis=1),
        ],
        axis=0,
    )


def _transform_box_between_calibrations(
    box, src_calibration, dst_calibration, boundary_step_px=4.0,
):
    """Map a raw-camera xyxy box into a canonical Aria camera.

    ADT 2D annotations are expressed in the raw fisheye image.  Mapping the
    four corners through the official ray unprojection/reprojection keeps the
    annotation in the same coordinate system as rectified RGB/depth.
    """
    x0, x1 = sorted((float(box[0]), float(box[2])))
    y0, y1 = sorted((float(box[1]), float(box[3])))
    source_size = np.asarray(src_calibration.get_image_size(), dtype=np.int64).reshape(-1)
    source_width, source_height = int(source_size[0]), int(source_size[1])
    x0, x1 = np.clip([x0, x1], 0.0, float(source_width - 1))
    y0, y1 = np.clip([y0, y1], 0.0, float(source_height - 1))
    if x1 < x0 or y1 < y0:
        return np.full((5,), np.nan, dtype=np.float32)
    points = []
    for u, v in _sample_box_boundary(x0, y0, x1, y1, boundary_step_px):
        ray = src_calibration.unproject([u, v])
        if ray is None:
            continue
        projected = dst_calibration.project(ray)
        if projected is not None:
            projected = np.asarray(projected, dtype=np.float64).reshape(2)
            if np.isfinite(projected).all():
                points.append(projected)
    if not points:
        return np.full((5,), np.nan, dtype=np.float32)
    points = np.stack(points, axis=0)
    destination_size = np.asarray(dst_calibration.get_image_size(), dtype=np.int64).reshape(-1)
    destination_width, destination_height = int(destination_size[0]), int(destination_size[1])
    result = np.asarray(
        [
            np.clip(points[:, 0].min(), 0.0, float(destination_width - 1)),
            np.clip(points[:, 1].min(), 0.0, float(destination_height - 1)),
            np.clip(points[:, 0].max(), 0.0, float(destination_width - 1)),
            np.clip(points[:, 1].max(), 0.0, float(destination_height - 1)),
            box[4],
        ],
        dtype=np.float32,
    )
    if result[2] < result[0] or result[3] < result[1]:
        return np.full((5,), np.nan, dtype=np.float32)
    return result


def _rotate_spatial(array, rotation):
    """Rotate an image-like array while preserving its channel convention."""
    if rotation == "none":
        return array
    if rotation == "cw90":
        return np.rot90(array, k=-1, axes=(-3, -2) if array.ndim >= 3 and array.shape[-3] in (1, 3) else (-2, -1))
    if rotation == "ccw90":
        return np.rot90(array, k=1, axes=(-3, -2) if array.ndim >= 3 and array.shape[-3] in (1, 3) else (-2, -1))
    raise ValueError(f"Unsupported image rotation: {rotation}")


def _rotate_xyxy_box(box, image_size, rotation):
    """Rotate an xyxy box using the same pixel transform as an image."""
    if rotation == "none":
        return np.asarray(box, dtype=np.float32).copy()
    width, height = int(image_size[0]), int(image_size[1])
    x0, y0, x1, y1 = [float(value) for value in box[:4]]
    if rotation == "cw90":
        points = [(height - 1 - y0, x0), (height - 1 - y0, x1), (height - 1 - y1, x0), (height - 1 - y1, x1)]
    elif rotation == "ccw90":
        points = [(y0, width - 1 - x0), (y0, width - 1 - x1), (y1, width - 1 - x0), (y1, width - 1 - x1)]
    else:
        raise ValueError(f"Unsupported image rotation: {rotation}")
    points = np.asarray(points, dtype=np.float32)
    return np.asarray([points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max(), box[4]], dtype=np.float32)


def _rotate_intrinsics(intrinsics, image_size, rotation):
    """Return positive-focal intrinsics in the rotated camera coordinate frame."""
    K = np.asarray(intrinsics, dtype=np.float32).copy()
    if rotation == "none":
        return K
    width, height = int(image_size[0]), int(image_size[1])
    rotated = np.eye(3, dtype=np.float32)
    if rotation == "cw90":
        rotated[0, 0] = K[1, 1]
        rotated[1, 1] = K[0, 0]
        rotated[0, 2] = height - 1 - K[1, 2]
        rotated[1, 2] = K[0, 2]
    elif rotation == "ccw90":
        rotated[0, 0] = K[1, 1]
        rotated[1, 1] = K[0, 0]
        rotated[0, 2] = K[1, 2]
        rotated[1, 2] = width - 1 - K[0, 2]
    else:
        raise ValueError(f"Unsupported image rotation: {rotation}")
    return rotated


def _camera_rotation_matrix(rotation):
    if rotation == "none":
        return np.eye(4, dtype=np.float32)
    matrix = np.eye(4, dtype=np.float32)
    if rotation == "cw90":
        matrix[:3, :3] = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)
    elif rotation == "ccw90":
        matrix[:3, :3] = np.asarray([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported image rotation: {rotation}")
    return matrix


def _load_adt_official_rectified_frames(seq_path, args):
    """Load ADT RGB/depth through the official Project Aria provider.

    This follows the ADT point-cloud tutorial: query depth using RGB device
    timestamps, use the official Fisheye624 calibration, and rectify both
    images into one linear canonical camera.  It avoids independently slicing
    the two VRS files, which previously produced an all-zero depth tensor.
    """
    if not ((seq_path / "video.vrs").exists() and (seq_path / "depth_images.vrs").exists()):
        return None
    try:
        from projectaria_tools.projects.adt import (
            AriaDigitalTwinDataPathsProvider,
            AriaDigitalTwinDataProvider,
        )
        from projectaria_tools.core.calibration import (
            distort_by_calibration,
            distort_depth_by_calibration,
            get_linear_camera_calibration,
        )
        from projectaria_tools.core.image import InterpolationMethod
        from projectaria_tools.core.stream_id import StreamId
    except ImportError as exc:
        raise ImportError("Official ADT rectification requires projectaria_tools") from exc

    provider = AriaDigitalTwinDataProvider(
        AriaDigitalTwinDataPathsProvider(str(seq_path)).get_datapaths()
    )
    stream_id = StreamId(_adt_stream_id_from_label(args.stream_label))
    source_calibration = provider.get_aria_camera_calibration(stream_id)
    if source_calibration is None:
        raise RuntimeError(f"No official ADT camera calibration for {stream_id}")
    source_size = np.asarray(source_calibration.get_image_size(), dtype=np.int64).reshape(-1)
    source_width, source_height = int(source_size[0]), int(source_size[1])
    focal = float(source_calibration.get_focal_lengths()[0]) * float(args.target_size) / float(source_width)
    canonical = get_linear_camera_calibration(
        int(args.target_size),
        int(args.target_size),
        focal,
        f"{args.stream_label}-canonical-linear",
        source_calibration.get_transform_device_camera(),
    )

    timestamps = [
        int(ts)
        for ts in provider.get_aria_device_capture_timestamps_ns(stream_id)
        if int(provider.get_start_time_ns()) <= int(ts) <= int(provider.get_end_time_ns())
    ]
    timestamps = timestamps[:: args.frame_stride]
    if args.max_frames is not None:
        timestamps = timestamps[: args.max_frames]
    if not timestamps:
        raise RuntimeError(f"No RGB timestamps within ADT GT bounds for {seq_path}")

    rgb_frames, depth_frames, depth_valid, depth_delta_ns = [], [], [], []
    valid_timestamps = []
    for timestamp_ns in timestamps:
        rgb_result = provider.get_aria_image_by_timestamp_ns(timestamp_ns, stream_id)
        depth_result = provider.get_depth_image_by_timestamp_ns(timestamp_ns, stream_id)
        if not rgb_result.is_valid():
            continue
        raw_rgb = rgb_result.data().to_numpy_array()
        raw_depth = depth_result.data().to_numpy_array() if depth_result.is_valid() else None
        rectified_rgb = distort_by_calibration(
            raw_rgb, canonical, source_calibration, InterpolationMethod.BILINEAR
        )
        if rectified_rgb.ndim == 2:
            rectified_rgb = np.repeat(rectified_rgb[..., None], 3, axis=-1)
        if args.adt_image_rotation != "none":
            rectified_rgb = np.rot90(rectified_rgb, k=-1 if args.adt_image_rotation == "cw90" else 1, axes=(0, 1))
        rgb_frames.append(np.asarray(rectified_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        if raw_depth is None:
            rectified_depth = np.zeros((args.target_size, args.target_size), dtype=np.float32)
            is_valid = False
            delta_ns = -1
        else:
            rectified_depth = distort_depth_by_calibration(
                raw_depth, canonical, source_calibration
            ).astype(np.float32)
            if args.adt_image_rotation != "none":
                rectified_depth = np.rot90(
                    rectified_depth,
                    k=-1 if args.adt_image_rotation == "cw90" else 1,
                    axes=(0, 1),
                )
            is_valid = bool(np.isfinite(rectified_depth).any() and np.count_nonzero(rectified_depth) > 0)
            delta_ns = int(depth_result.dt_ns())
        depth_frames.append(rectified_depth[None])
        depth_valid.append(is_valid)
        depth_delta_ns.append(delta_ns)
        valid_timestamps.append(timestamp_ns)

    if not rgb_frames:
        raise RuntimeError(f"ADT provider returned no valid RGB frames for {seq_path}")
    rgb_np = np.stack(rgb_frames, axis=0)
    depth_np = np.stack(depth_frames, axis=0)
    frame_timestamps = np.asarray(valid_timestamps, dtype=np.int64)
    calibration_details = {
        "schema_version": ADT_CANONICAL_CALIBRATION_VERSION,
        "source_model": str(source_calibration.get_model_name()),
        "source_image_size": [source_width, source_height],
        "source_projection_model": str(source_calibration.get_model_name()),
        "source_projection_params": np.asarray(source_calibration.get_projection_params()).reshape(-1).tolist(),
        "canonical_model": str(canonical.get_model_name()),
        "canonical_image_size": [args.target_size, args.target_size],
        "projection_model": str(canonical.get_model_name()),
        "projection_params": np.asarray(canonical.get_projection_params()).reshape(-1).tolist(),
        "projection_params_padded": (np.asarray(canonical.get_projection_params()).reshape(-1).tolist() + [0.0] * max(0, 16 - len(np.asarray(canonical.get_projection_params()).reshape(-1)))),
        "intrinsics_valid": True,
        "intrinsics_quality": "official_projectaria_canonical",
        "canonical_focal_lengths": canonical.get_focal_lengths().tolist(),
        "canonical_principal_point": canonical.get_principal_point().tolist(),
        "canonical_undistort_applied": True,
        "image_rotation": args.adt_image_rotation,
        "registration_method": "AriaDigitalTwinDataProvider.timestamp_query+distort_depth_by_calibration",
        "depth_unit": "millimeters",
    }
    return {
        "rgb": rgb_np,
        "depth": depth_np,
        "depth_valid": np.asarray(depth_valid, dtype=np.bool_),
        "depth_delta_ns": np.asarray(depth_delta_ns, dtype=np.int64),
        "timestamps_ns": frame_timestamps,
        "original_hw": (source_height, source_width),
        "source": "adt_provider:official_fisheye624_rectified",
        "source_calibration": source_calibration,
        "canonical_calibration": canonical,
        "calibration_details": calibration_details,
    }


def _load_intrinsics(seq_path, frame_timestamps_ns, stream_label, original_hw, target_size, return_details=False):
    path = seq_path / "mps" / "slam" / "online_calibration.jsonl"
    fallback = np.asarray([[50.0, 0.0, target_size / 2.0], [0.0, 50.0, target_size / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    details = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "source": "fallback",
        "stream_label": stream_label,
        "projection_model": "unknown",
        "projection_params": [],
        "projection_params_padded": [],
        "distortion_preserved": False,
        "canonical_undistort_applied": False,
        "intrinsics_valid": False,
        "intrinsics_quality": "invalid_fallback",
        "note": "Fallback K is not a calibrated pinhole model and must not be used for metric projection.",
    }
    def finish(value, source, calibration=None):
        if calibration is not None:
            projection = calibration.get("Projection", {})
            model = projection.get("Model") or projection.get("model") or projection.get("Type") or projection.get("type") or "unknown"
            params = projection.get("Params", projection.get("params", []))
            details.update({
                "source": source,
                "projection_model": str(model),
                "projection_params": list(params),
                "projection_params_padded": list(params) + [0.0] * max(0, 16 - len(params)),
                "distortion_preserved": len(params) > 3,
                "intrinsics_valid": len(params) >= 3,
                "intrinsics_quality": "approximate_pinhole" if len(params) >= 3 else "invalid",
                "note": "K is a resize-scaled approximation; no canonical undistortion was applied and the original projection model/params are retained separately.",
            })
        if return_details:
            return value, source, details
        return value, source
    if not path.exists():
        return finish(np.repeat(fallback[None], len(frame_timestamps_ns), axis=0), "fallback")

    timestamps = []
    intrinsics = []
    calibrations = []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            timestamp_ns = int(record.get("utc_timestamp_ns", -1))
            if timestamp_ns < 0:
                timestamp_ns = int(record.get("tracking_timestamp_us", -1)) * 1000
            if timestamp_ns < 0:
                continue
            chosen = None
            for cam in record.get("CameraCalibrations", []):
                if cam.get("Label") == stream_label:
                    chosen = cam
                    break
            if chosen is None:
                continue
            params = chosen.get("Projection", {}).get("Params", [])
            if len(params) < 3:
                continue
            orig_h, orig_w = original_hw
            scale_x = float(target_size) / float(orig_w)
            scale_y = float(target_size) / float(orig_h)
            focal = float(params[0])
            cx = float(params[1])
            cy = float(params[2])
            intrinsics.append(np.asarray([[focal * scale_x, 0.0, cx * scale_x], [0.0, focal * scale_y, cy * scale_y], [0.0, 0.0, 1.0]], dtype=np.float32))
            calibrations.append(chosen)
            timestamps.append(timestamp_ns)

    if not timestamps:
        return finish(np.repeat(fallback[None], len(frame_timestamps_ns), axis=0), "fallback")
    order = np.argsort(timestamps)
    timestamps = np.asarray(timestamps, dtype=np.int64)[order]
    intrinsics = np.stack(intrinsics, axis=0)[order]
    calibrations = [calibrations[int(i)] for i in order]
    nearest = _nearest_indices(np.asarray(frame_timestamps_ns, dtype=np.int64), timestamps)
    chosen_calibration = calibrations[int(nearest[0])] if len(nearest) else calibrations[0]
    return finish(intrinsics[nearest], str(path.relative_to(seq_path)), chosen_calibration)


def _find_exported_files(seq_path, candidate_dirs, extensions):
    for rel_dir in candidate_dirs:
        candidate_dir = seq_path / rel_dir
        if not candidate_dir.is_dir():
            continue
        files = sorted(path for path in candidate_dir.iterdir() if path.suffix.lower() in extensions)
        if files:
            return files, rel_dir
    return [], ""


def _timestamp_from_filename(path):
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    if not digits:
        return None
    value = int(digits)
    if value < 10**9:
        return None
    if value < 10**12:
        value *= 1000
    return value


def _adt_stream_id_from_label(stream_label):
    if stream_label == "camera-rgb":
        return "214-1"
    # ADT depth_images.vrs stores unnamed streams. Accept an explicit numeric
    # stream id such as 345-1; never guess from the RGB stream.
    return stream_label


def _resolve_stream_id(provider, stream_label):
    if not stream_label:
        raise ValueError("A non-empty stream label or numeric stream id is required")
    stream_id = provider.get_stream_id_from_label(stream_label)
    if stream_id is not None:
        return stream_id
    try:
        from projectaria_tools.core.stream_id import StreamId
        return StreamId(stream_label)
    except Exception as exc:
        raise ValueError(
            f"Cannot resolve stream={stream_label!r}; available streams are "
            f"{[str(item) for item in provider.get_all_streams()]}"
        ) from exc


def _load_rgb_from_exported_images(seq_path, target_size, max_frames, frame_stride):
    files, rel_dir = _find_exported_files(seq_path, EXPORTED_RGB_DIRS, IMAGE_EXTENSIONS)
    if not files:
        return None
    selected = files[::frame_stride]
    if max_frames is not None:
        selected = selected[:max_frames]
    frames = []
    timestamps = []
    original_hw = None
    for path in selected:
        image = Image.open(path).convert("RGB")
        if original_hw is None:
            original_hw = (image.height, image.width)
        image = image.resize((target_size, target_size), Image.Resampling.LANCZOS)
        frames.append(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        timestamps.append(_timestamp_from_filename(path))
    return np.stack(frames, axis=0), timestamps, rel_dir, original_hw


def _record_timestamp_ns(record):
    if record is None:
        return None
    for name in (
        "capture_timestamp_ns",
        "timestamp_ns",
        "device_time_ns",
        "capture_timestamp",
        "device_timestamp",
    ):
        value = getattr(record, name, None)
        if value is None:
            continue
        value = value() if callable(value) else value
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    if hasattr(record, "capture_timestamp_ns"):
        try:
            return int(record.capture_timestamp_ns())
        except Exception:
            pass
    tracking = getattr(record, "tracking_timestamp", None)
    if tracking is not None:
        try:
            return int(tracking.total_seconds() * 1e9)
        except Exception:
            pass
    return None


def _stream_id(provider, stream_label):
    if not stream_label:
        raise ValueError("A non-empty ADT stream label is required")
    return _resolve_stream_id(provider, stream_label)


def _get_vrs_stream_timestamps(seq_path, vrs_name, stream_label):
    """Return device-domain timestamps from a VRS image stream.

    ADT's RGB and depth assets are stored in separate VRS files and do not
    necessarily start at the same wall-clock time.  Reading the index first
    lets callers select the common time interval before decoding any images.
    """
    vrs_path = seq_path / vrs_name
    if not vrs_path.exists():
        return None
    try:
        from projectaria_tools.core import data_provider
        from projectaria_tools.core.sensor_data import TimeDomain
    except ImportError as exc:
        raise ImportError(
            "VRS timestamp inspection requires projectaria_tools."
        ) from exc
    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    stream_id = _stream_id(provider, stream_label)
    timestamps = provider.get_timestamps_ns(stream_id, TimeDomain.DEVICE_TIME)
    return np.asarray(timestamps, dtype=np.int64)


def _common_vrs_time_window(seq_path, rgb_stream_label, depth_stream_label):
    """Find the closed time interval shared by RGB and ADT depth VRS."""
    rgb_ts = _get_vrs_stream_timestamps(seq_path, "video.vrs", rgb_stream_label)
    depth_ts = _get_vrs_stream_timestamps(seq_path, "depth_images.vrs", depth_stream_label)
    if rgb_ts is None or depth_ts is None or len(rgb_ts) == 0 or len(depth_ts) == 0:
        return None
    start = max(int(rgb_ts[0]), int(depth_ts[0]))
    end = min(int(rgb_ts[-1]), int(depth_ts[-1]))
    return (start, end) if start <= end else None


def _load_vrs_image_data(
    seq_path,
    vrs_name,
    target_size,
    max_frames,
    frame_stride,
    stream_label,
    as_depth=False,
    target_timestamps=None,
    time_window=None,
):
    vrs_path = seq_path / vrs_name
    if not vrs_path.exists():
        return None
    try:
        from projectaria_tools.core import data_provider
    except ImportError as exc:
        raise ImportError(
            "ADT VRS reading requires projectaria_tools. Install it or export RGB/depth "
            f"frames into one of {EXPORTED_RGB_DIRS + EXPORTED_DEPTH_DIRS} under {seq_path}."
        ) from exc

    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    if provider is None:
        raise RuntimeError(f"Could not create Project Aria VRS provider for {vrs_path}")
    stream_id = _stream_id(provider, stream_label)
    total = int(provider.get_num_data(stream_id))
    indexed_timestamps = _get_vrs_stream_timestamps(seq_path, vrs_name, stream_label)
    if indexed_timestamps is not None and len(indexed_timestamps) != total:
        indexed_timestamps = None

    if target_timestamps is not None and indexed_timestamps is not None:
        target = np.asarray(target_timestamps, dtype=np.int64).reshape(-1)
        indices = _nearest_indices(target, indexed_timestamps).tolist()
        # Keep one source index per target timestamp.  Duplicates are valid
        # when the target stream is denser; preserving this cardinality is
        # required for frame-aligned RGB/depth tensors.
        indices = [int(i) for i in indices]
    else:
        indices = list(range(0, total, frame_stride))
        if time_window is not None and indexed_timestamps is not None:
            start, end = map(int, time_window)
            indices = [i for i in indices if start <= int(indexed_timestamps[i]) <= end]
    if max_frames is not None and target_timestamps is None:
        indices = indices[:max_frames]

    frames = []
    timestamps = []
    original_hw = None
    for idx in indices:
        packet = provider.get_image_data_by_index(stream_id, int(idx))
        image_data = packet[0] if isinstance(packet, tuple) else packet
        record = packet[1] if isinstance(packet, tuple) and len(packet) > 1 else None
        image = image_data.to_numpy_array() if hasattr(image_data, "to_numpy_array") else np.asarray(image_data)
        if original_hw is None:
            original_hw = tuple(image.shape[:2])
        if as_depth:
            if image.ndim == 3:
                image = image[..., 0]
            depth_img = Image.fromarray(image.astype(np.float32))
            depth_img = depth_img.resize((target_size, target_size), Image.Resampling.NEAREST)
            frames.append(np.asarray(depth_img, dtype=np.float32)[None])
        else:
            if image.ndim == 2:
                image = np.repeat(image[..., None], 3, axis=-1)
            if image.shape[-1] == 4:
                image = image[..., :3]
            rgb_img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
            rgb_img = rgb_img.resize((target_size, target_size), Image.Resampling.LANCZOS)
            frames.append(np.asarray(rgb_img, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        timestamp = _record_timestamp_ns(record)
        if timestamp is None and indexed_timestamps is not None:
            timestamp = int(indexed_timestamps[idx])
        timestamps.append(timestamp)
    if not frames:
        raise RuntimeError(f"No frames read from {vrs_path} stream={stream_label}")
    return np.stack(frames, axis=0), timestamps, f"{vrs_name}:{stream_label}", original_hw


def _load_rgb_frames(seq_path, args, time_window=None):
    exported = _load_rgb_from_exported_images(seq_path, args.target_size, args.max_frames, args.frame_stride)
    if exported is not None:
        return exported
    vrs = _load_vrs_image_data(
        seq_path, "video.vrs", args.target_size, args.max_frames, args.frame_stride,
        args.stream_label, time_window=time_window
    )
    if vrs is None:
        raise FileNotFoundError(
            f"No RGB frames found under {seq_path}. Provide exported frames in one of "
            f"{EXPORTED_RGB_DIRS}, or keep video.vrs and install projectaria_tools."
        )
    return vrs


def _load_exported_depth(seq_path, target_size, max_frames, frame_stride):
    files, rel_dir = _find_exported_files(seq_path, EXPORTED_DEPTH_DIRS, DEPTH_EXTENSIONS)
    if not files:
        return None
    selected = files[::frame_stride]
    if max_frames is not None:
        selected = selected[:max_frames]
    frames = []
    timestamps = []
    for path in selected:
        if path.suffix.lower() == ".npy":
            depth = np.load(path).astype(np.float32)
            depth_img = Image.fromarray(depth)
        else:
            depth_img = Image.open(path)
        depth_img = depth_img.resize((target_size, target_size), Image.Resampling.NEAREST)
        frames.append(np.asarray(depth_img, dtype=np.float32)[None])
        timestamps.append(_timestamp_from_filename(path))
    return np.stack(frames, axis=0), timestamps, rel_dir


def _normalize_depth_units(depth, unit):
    depth = depth.astype(np.float32, copy=False)
    if unit == "meters":
        return depth, "meters"
    if unit == "millimeters":
        return depth * 0.001, "millimeters_to_meters"
    finite = depth[np.isfinite(depth)]
    if finite.size == 0:
        return depth, "auto_unknown"
    median = float(np.median(finite))
    if median > 50.0:
        return depth * 0.001, "auto_millimeters_to_meters"
    return depth, "auto_meters"


def _align_frame_stack_to_timestamps(stack, source_timestamps, target_timestamps, max_delta_ns=None, return_details=False):
    if stack is None:
        result = (None, {"valid": np.zeros((len(target_timestamps),), dtype=np.bool_), "delta_ns": np.full((len(target_timestamps),), -1, dtype=np.int64), "method": "missing"})
        return result if return_details else None
    if len(source_timestamps) == len(stack) and all(ts is not None for ts in source_timestamps):
        source = np.asarray(source_timestamps, dtype=np.int64)
        target = np.asarray(target_timestamps, dtype=np.int64)
        nearest, delta_ns = _nearest_indices_with_delta(target, source)
        valid = np.ones((len(target),), dtype=np.bool_) if max_delta_ns is None else delta_ns <= max_delta_ns
        aligned = stack[nearest].copy()
        if aligned.ndim >= 2:
            aligned[~valid] = 0
        details = {"valid": valid, "delta_ns": delta_ns, "method": "nearest_timestamp"}
        return (aligned, details) if return_details else aligned
    aligned = stack[: len(target_timestamps)]
    valid = np.arange(len(target_timestamps)) < len(stack)
    details = {"valid": valid, "delta_ns": np.full((len(target_timestamps),), -1, dtype=np.int64), "method": "sequence_fallback_no_timestamps"}
    return (aligned, details) if return_details else aligned


def _load_adt_depth(seq_path, args, rgb_timestamps, return_details=False):
    def finish(depth, source, alignment):
        return (depth, source, alignment) if return_details else (depth, source)
    exported = _load_exported_depth(seq_path, args.target_size, args.max_frames, args.frame_stride)
    if exported is not None:
        depth, timestamps, source = exported
        depth, alignment = _align_frame_stack_to_timestamps(depth, timestamps, rgb_timestamps, int(args.max_time_delta_ms * 1e6), return_details=True)
        depth, unit_source = _normalize_depth_units(depth, args.adt_depth_unit)
        return finish(depth, f"{source}:{unit_source}", alignment)
    if not args.depth_stream_label:
        raise ValueError("--depth_stream_label is required with --prefer_adt_depth when using depth_images.vrs")
    label = args.depth_stream_label
    vrs = _load_vrs_image_data(
        seq_path, "depth_images.vrs", args.target_size, args.max_frames, args.frame_stride,
        label, as_depth=True, target_timestamps=rgb_timestamps
    )
    if vrs is None:
        alignment = {
            "valid": np.zeros((len(rgb_timestamps),), dtype=np.bool_),
            "delta_ns": np.full((len(rgb_timestamps),), -1, dtype=np.int64),
            "method": "missing",
        }
        return finish(None, "", alignment)
    depth, timestamps, source, _original_hw = vrs
    depth, alignment = _align_frame_stack_to_timestamps(
        depth, timestamps, rgb_timestamps, int(args.max_time_delta_ms * 1e6), return_details=True
    )
    depth, unit_source = _normalize_depth_units(depth, args.adt_depth_unit)
    return finish(depth, f"{source}:{unit_source}", alignment)


def _frame_timestamps(raw_timestamps, trajectory):
    raw = [ts for ts in raw_timestamps if ts is not None]
    if len(raw) == len(raw_timestamps):
        return np.asarray(raw_timestamps, dtype=np.int64)
    traj_ts = trajectory["timestamps_ns"]
    count = len(raw_timestamps)
    if count <= len(traj_ts):
        return traj_ts[:count]
    pad = np.repeat(traj_ts[-1], count - len(traj_ts))
    return np.concatenate([traj_ts, pad]).astype(np.int64)


def _save_string_dataset(group, name, values):
    string_dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=string_dtype)


def _se3_to_matrix(transform):
    """Convert a Project Aria Sophus SE3 (or matrix-like value) to 4x4."""
    if hasattr(transform, "to_matrix"):
        return np.asarray(transform.to_matrix(), dtype=np.float32)
    matrix = np.asarray(transform, dtype=np.float32)
    if matrix.shape == (3, 4):
        result = np.eye(4, dtype=np.float32)
        result[:3] = matrix
        return result
    if matrix.shape != (4, 4):
        raise ValueError(f"Expected SE3 or 3x4/4x4 matrix, got shape {matrix.shape}")
    return matrix


def _depth_to_camera_points(depth, intrinsics):
    """Back-project a rectified depth map into canonical camera coordinates."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    height, width = depth.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    z = depth
    x = (xx - float(intrinsics[0, 2])) * z / float(intrinsics[0, 0])
    y = (yy - float(intrinsics[1, 2])) * z / float(intrinsics[1, 1])
    return np.stack([x, y, z], axis=-1)


def _transform_points(points, transform):
    flat = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    homogeneous = np.concatenate([flat, np.ones((len(flat), 1), dtype=np.float32)], axis=1)
    return (homogeneous @ np.asarray(transform, dtype=np.float32).T)[:, :3].reshape(points.shape)


def _save_ply(points, colors, path, require_positive_z=False, valid_mask=None):
    """Save finite colored points; positive-z filtering is only for camera-frame clouds."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    valid = np.isfinite(points).all(axis=1) & np.isfinite(colors).all(axis=1)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=np.bool_).reshape(-1)
    if require_positive_z:
        valid &= points[:, 2] > 0
    points, colors = points[valid], colors[valid]
    with open(path, "w") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, colors):
            handle.write(
                f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def _depth_preview(depth):
    depth = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    preview = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], [2, 98])
        if hi <= lo:
            hi = lo + 1e-6
        preview[valid] = np.clip((depth[valid] - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(preview, mode="L").convert("RGB")


def _normal_preview(normal):
    normal = np.asarray(normal, dtype=np.float32)
    if normal.ndim == 3 and normal.shape[0] == 3:
        normal = normal.transpose(1, 2, 0)
    if not np.isfinite(normal).any() or float(np.abs(normal).max()) == 0.0:
        return Image.new("RGB", normal.shape[:2], (0, 0, 0))
    normal = np.nan_to_num(normal, nan=0.0)
    scale = max(float(np.abs(normal).max()), 1.0)
    values = np.clip((normal / scale + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return Image.fromarray(values, mode="RGB")


def _draw_boxes(image, boxes, valid, labels=None):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for index, box in enumerate(np.asarray(boxes)):
        if not bool(valid[index]) or not np.isfinite(box[:4]).all():
            continue
        x0, y0, x1, y1 = [int(round(value)) for value in box[:4]]
        x0, x1 = sorted((max(0, min(width - 1, x0)), max(0, min(width - 1, x1))))
        y0, y1 = sorted((max(0, min(height - 1, y0)), max(0, min(height - 1, y1))))
        draw.rectangle((x0, y0, x1, y1), outline=(255, 40, 40), width=2)
        if labels is not None and index < len(labels):
            draw.text((x0 + 2, y0 + 2), str(labels[index])[:32], fill=(255, 255, 0))
    return image


def _save_debug_sequence(
    seq_debug_dir, rgb, depth, normal, boxes, box_valid, labels, intrinsics,
    ego_motion, camera_pose_world, timestamps_ns, depth_valid_mask,
    max_frames=None,
):
    seq_debug_dir = Path(seq_debug_dir)
    rgb_dir = seq_debug_dir / "rgb_rectified"
    depth_dir = seq_debug_dir / "depth_rectified"
    normal_dir = seq_debug_dir / "normal"
    overlay_dir = seq_debug_dir / "bbox_overlay"
    cloud_camera_dir = seq_debug_dir / "pointcloud_camera"
    cloud_world_dir = seq_debug_dir / "pointcloud_world"
    for directory in (rgb_dir, depth_dir, normal_dir, overlay_dir, cloud_camera_dir, cloud_world_dir):
        directory.mkdir(parents=True, exist_ok=True)

    limit = len(rgb) if max_frames is None else min(len(rgb), int(max_frames))
    for frame_idx in range(limit):
        rgb_hwc = np.clip(rgb[frame_idx].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
        rgb_image = Image.fromarray(rgb_hwc, mode="RGB")
        depth_frame = depth[frame_idx, 0] if depth.ndim == 4 else depth[frame_idx]
        depth_image = _depth_preview(depth_frame)
        normal_image = _normal_preview(normal[frame_idx])
        rgb_image.save(rgb_dir / f"{frame_idx:06d}.png")
        depth_image.save(depth_dir / f"{frame_idx:06d}.png")
        Image.fromarray(np.clip(depth_frame * 1000.0, 0, 65535).astype(np.uint16)).save(
            depth_dir / f"{frame_idx:06d}.uint16.png"
        )
        normal_image.save(normal_dir / f"{frame_idx:06d}.png")
        overlay = _draw_boxes(
            rgb_image, boxes[frame_idx], box_valid[frame_idx], labels
        )
        overlay.save(overlay_dir / f"{frame_idx:06d}.png")

        camera_points = _depth_to_camera_points(depth_frame, intrinsics[frame_idx])
        world_points = _transform_points(camera_points, camera_pose_world[frame_idx])
        colors = rgb_hwc
        point_valid = np.isfinite(depth_frame) & (depth_frame > 0)
        _save_ply(
            camera_points, colors, cloud_camera_dir / f"{frame_idx:06d}.ply",
            require_positive_z=True, valid_mask=point_valid,
        )
        _save_ply(
            world_points, colors, cloud_world_dir / f"{frame_idx:06d}.ply",
            valid_mask=point_valid,
        )
        with open(seq_debug_dir / f"{frame_idx:06d}.json", "w") as handle:
            json.dump({
                "frame_index": frame_idx,
                "timestamp_ns": int(timestamps_ns[frame_idx]),
                "depth_valid_fraction": float(depth_valid_mask[frame_idx].mean()),
                "cam_intrinsics": np.asarray(intrinsics[frame_idx]).tolist(),
                "ego_motion_world_device": np.asarray(ego_motion[frame_idx]).tolist(),
                "camera_pose_world": np.asarray(camera_pose_world[frame_idx]).tolist(),
            }, handle, indent=2)


def _sequence_summary(seq_path):
    metadata = _load_json(seq_path / "metadata.json")
    instances = _load_json(seq_path / "instances.json")
    rgb_files, rgb_dir = _find_exported_files(seq_path, EXPORTED_RGB_DIRS, IMAGE_EXTENSIONS)
    depth_files, depth_dir = _find_exported_files(seq_path, EXPORTED_DEPTH_DIRS, DEPTH_EXTENSIONS)
    summary = {
        "sequence": seq_path.name,
        "has_video_vrs": (seq_path / "video.vrs").exists(),
        "has_depth_vrs": (seq_path / "depth_images.vrs").exists(),
        "has_segmentation_vrs": (seq_path / "segmentations.vrs").exists(),
        "has_projectaria_tools": False,
        "exported_rgb_dir": rgb_dir,
        "num_exported_rgb_frames": len(rgb_files),
        "exported_depth_dir": depth_dir,
        "num_exported_depth_frames": len(depth_files),
        "metadata": {
            "dataset_name": metadata.get("dataset_name", ""),
            "dataset_version": metadata.get("dataset_version", ""),
            "scene": metadata.get("scene", ""),
            "serial": metadata.get("serial", ""),
        },
        "num_instances": len(instances),
        "num_3d_bbox_rows": len(_read_csv_rows(seq_path / "3d_bounding_box.csv")),
        "num_2d_bbox_rows": len(_read_csv_rows(seq_path / "2d_bounding_box.csv")),
        "num_scene_object_rows": len(_read_csv_rows(seq_path / "scene_objects.csv")),
    }
    try:
        import projectaria_tools  # noqa: F401
        summary["has_projectaria_tools"] = True
    except ImportError:
        pass
    try:
        trajectory = _load_trajectory(seq_path)
        summary["trajectory_source"] = trajectory["path"]
        summary["num_trajectory_poses"] = int(len(trajectory["timestamps_ns"]))
    except FileNotFoundError:
        summary["trajectory_source"] = ""
        summary["num_trajectory_poses"] = 0
    return summary


def process_adt():
    """
    处理 Aria Digital Twin 数据集。
    依赖：ADT 官方工具下载了 VRS 数据并提取出了 RGB 与 GT Poses。
    注意：由于 ADT 数据需要签署协议并通过 projectaria_tools 访问，本脚本假设您已将提取出的序列帧和位姿文件存放在 raw_dir 下。
    """
    args = parse_args()
    if args.feature_batch_size < 1:
        raise ValueError("feature_batch_size must be >= 1")
    if not args.dry_run_schema:
        _validate_target_size(args.target_size)
    os.makedirs(args.out_dir, exist_ok=True)
    sequences = _sequence_dirs(args.raw_dir)
    if args.max_sequences is not None:
        sequences = sequences[: args.max_sequences]

    if args.dry_run_schema:
        print(json.dumps([_sequence_summary(seq_path) for seq_path in sequences], indent=2, ensure_ascii=False))
        return

    torch = None
    siglip = None
    pi3 = None
    device = None

    for seq_path in tqdm(sequences, desc="Processing ADT Sequences"):
        h5_path = Path(args.out_dir) / f"adt_{seq_path.name}.h5"
        partial_h5_path = h5_path.with_suffix(".partial.h5")
        if args.skip_existing and h5_path.exists() and _is_complete_h5(h5_path):
            continue
        
        metadata = _load_json(seq_path / "metadata.json")
        trajectory = _load_trajectory(seq_path)
        official_adt = None
        if args.undistort_adt:
            official_adt = _load_adt_official_rectified_frames(seq_path, args)
        time_window = None
        if official_adt is None and args.prefer_adt_depth and args.depth_stream_label and not _find_exported_files(
            seq_path, EXPORTED_DEPTH_DIRS, DEPTH_EXTENSIONS
        )[0]:
            time_window = _common_vrs_time_window(
                seq_path, args.stream_label, args.depth_stream_label
            )
        if official_adt is not None:
            rgb_np = official_adt["rgb"]
            raw_frame_timestamps = official_adt["timestamps_ns"]
            rgb_source = official_adt["source"]
            original_hw = official_adt["original_hw"]
            frame_timestamps = official_adt["timestamps_ns"]
        else:
            rgb_np, raw_frame_timestamps, rgb_source, original_hw = _load_rgb_frames(
                seq_path, args, time_window=time_window
            )
            frame_timestamps = _frame_timestamps(raw_frame_timestamps, trajectory)
        nearest_pose_idx, pose_delta_ns = _nearest_indices_with_delta(frame_timestamps, trajectory["timestamps_ns"])
        pose_valid = pose_delta_ns <= int(args.max_time_delta_ms * 1e6)
        ego_motion_gt = trajectory["poses"][nearest_pose_idx]
        trajectory_quality = trajectory["quality_scores"][nearest_pose_idx]

        if not args.skip_learned_features and (siglip is None or pi3 is None):
            import torch as torch_module
            try:
                from data_pipeline.siglip2_wrapper import SigLIP2FeatureExtractor
                from data_pipeline.pi3_wrapper import Pi3GeometryExtractor
            except ImportError:
                from siglip2_wrapper import SigLIP2FeatureExtractor
                from pi3_wrapper import Pi3GeometryExtractor

            torch = torch_module
            device = "cuda" if torch.cuda.is_available() else "cpu"
            siglip = SigLIP2FeatureExtractor(device=device)
            pi3 = Pi3GeometryExtractor(device=device)

        T = rgb_np.shape[0]
        if not args.skip_learned_features:
            # Long ADT sequences contain thousands of frames.  Keep only one
            # inference chunk on the device at a time; the old implementation
            # materialized all Pi3 outputs and all SigLIP features together.
            depth_np = normal_np = point_cloud_np = pi3_intrinsics_np = siglip_features = None
            for chunk_start in range(0, T, args.feature_batch_size):
                chunk_end = min(T, chunk_start + args.feature_batch_size)
                print(
                    f"[ADT features] {seq_path.name}: frames {chunk_start}:{chunk_end}/{T} "
                    f"(Pi3 window={args.feature_batch_size})",
                    flush=True,
                )
                frames_chunk = torch.from_numpy(rgb_np[chunk_start:chunk_end]).unsqueeze(0).to(device)
                depth_chunk, normal_chunk, _pose_chunk, point_cloud_chunk, _world_chunk, intr_chunk = pi3.extract_geometry(
                    frames_chunk, max_frames=args.feature_batch_size
                )
                siglip_chunk = siglip.extract_dense_features(frames_chunk[0]).cpu().numpy()
                depth_chunk = depth_chunk[0].cpu().numpy()
                normal_chunk = normal_chunk[0].cpu().numpy()
                point_cloud_chunk = point_cloud_chunk[0].cpu().numpy()
                intr_chunk = intr_chunk[0].cpu().numpy()
                if depth_np is None:
                    depth_np = np.empty((T, *depth_chunk.shape[1:]), dtype=np.float32)
                    normal_np = np.empty((T, *normal_chunk.shape[1:]), dtype=np.float32)
                    point_cloud_np = np.empty((T, *point_cloud_chunk.shape[1:]), dtype=np.float32)
                    pi3_intrinsics_np = np.empty((T, *intr_chunk.shape[1:]), dtype=np.float32)
                    siglip_features = np.empty((T, *siglip_chunk.shape[1:]), dtype=np.float32)
                depth_np[chunk_start:chunk_end] = depth_chunk
                normal_np[chunk_start:chunk_end] = normal_chunk
                point_cloud_np[chunk_start:chunk_end] = point_cloud_chunk
                pi3_intrinsics_np[chunk_start:chunk_end] = intr_chunk
                siglip_features[chunk_start:chunk_end] = siglip_chunk
                del frames_chunk, depth_chunk, normal_chunk, point_cloud_chunk, intr_chunk, siglip_chunk
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
                else:
                    # PyTorch's CPU allocator can retain large freed blocks
                    # across hundreds of Pi3 calls.  Trim libc when available
                    # so long ADT episodes do not accumulate allocator peaks.
                    try:
                        import ctypes
                        ctypes.CDLL("libc.so.6").malloc_trim(0)
                    except (OSError, AttributeError):
                        pass
            depth_source = "pi3"
            depth_alignment = {"valid": np.ones((T,), dtype=np.bool_), "delta_ns": np.full((T,), -1, dtype=np.int64), "method": "pi3_same_rgb_input"}
            if official_adt is not None:
                official_depth = official_adt["depth"] * 0.001
                depth_np = official_depth
                depth_source = "adt_provider:official_fisheye624_rectified_millimeters_to_meters"
                depth_alignment = {
                    "valid": official_adt["depth_valid"],
                    "delta_ns": official_adt["depth_delta_ns"],
                    "method": "adt_provider_rgb_timestamp_query_rectified",
                }
            elif args.prefer_adt_depth:
                adt_depth, depth_source_candidate, depth_alignment = _load_adt_depth(seq_path, args, frame_timestamps, return_details=True)
                if adt_depth is not None and adt_depth.shape[0] == T:
                    depth_np = adt_depth
                    depth_source = depth_source_candidate
            normal_source = "pi3"
            point_cloud_source = "pi3"
            siglip_source = "siglip2"
        elif official_adt is not None:
            depth_np = official_adt["depth"] * 0.001
            normal_np = np.zeros((T, 3, args.target_size, args.target_size), dtype=np.float32)
            point_cloud_np = np.zeros((T, 3, args.target_size, args.target_size), dtype=np.float32)
            pi3_intrinsics_np = np.zeros((T, 3, 3), dtype=np.float32)
            depth_source = "adt_provider:official_fisheye624_rectified_millimeters_to_meters"
            depth_alignment = {
                "valid": official_adt["depth_valid"],
                "delta_ns": official_adt["depth_delta_ns"],
                "method": "adt_provider_rgb_timestamp_query_rectified",
            }
            siglip_features = np.zeros((T, 768, args.target_size // 16, args.target_size // 16), dtype=np.float32)
            normal_source = "placeholder_zero_skip_learned_features"
            point_cloud_source = "placeholder_zero_skip_learned_features"
            siglip_source = "placeholder_zero_skip_learned_features"
        else:
            raise ValueError("--skip_learned_features requires official ADT rectified frames")
        depth_valid_mask = np.isfinite(depth_np) & (depth_np > 0)
        if depth_valid_mask.ndim == 4:
            depth_valid_mask = depth_valid_mask[:, 0]
        depth_valid_mask &= np.asarray(depth_alignment["valid"], dtype=np.bool_)[:, None, None]
        
        # 3. SigLIP features are extracted above unless fast validation mode is enabled.

        gt_3d = _load_3d_gt(seq_path, frame_timestamps)
        gt_2d, gt_2d_resized, gt_2d_valid = _load_2d_gt(
            seq_path,
            frame_timestamps,
            gt_3d["object_uids"],
            original_hw,
            args.target_size,
            stream_id=_adt_stream_id_from_label(args.stream_label),
            src_calibration=(official_adt["source_calibration"] if official_adt is not None else None),
            dst_calibration=(official_adt["canonical_calibration"] if official_adt is not None else None),
            image_rotation=(args.adt_image_rotation if official_adt is not None else "none"),
            boundary_step_px=args.bbox_boundary_step_px,
        )
        gt_2d_geometry_valid = _bbox_geometry_valid(gt_2d_resized, gt_2d_valid)
        if official_adt is not None:
            canonical = official_adt["canonical_calibration"]
            canonical_k = np.eye(3, dtype=np.float32)
            canonical_k[0, 0] = float(canonical.get_focal_lengths()[0])
            canonical_k[1, 1] = float(canonical.get_focal_lengths()[1])
            canonical_k[0, 2] = float(canonical.get_principal_point()[0])
            canonical_k[1, 2] = float(canonical.get_principal_point()[1])
            canonical_k = _rotate_intrinsics(
                canonical_k, (args.target_size, args.target_size), args.adt_image_rotation
            )
            cam_intrinsics = np.repeat(canonical_k[None], T, axis=0)
            calibration_details = official_adt["calibration_details"]
            calibration_details = dict(calibration_details)
            calibration_details["image_rotation"] = args.adt_image_rotation
            calibration_details["rotated_focal_lengths"] = canonical_k.diagonal()[:2].tolist()
            calibration_details["rotated_principal_point"] = canonical_k[:2, 2].tolist()
            intrinsics_source = "projectaria_tools:canonical_linear_calibration"
            device_camera_pose = _se3_to_matrix(canonical.get_transform_device_camera())
            image_rotation_camera = _camera_rotation_matrix(args.adt_image_rotation)
            device_camera_pose = device_camera_pose @ np.linalg.inv(image_rotation_camera)
        else:
            cam_intrinsics, intrinsics_source, calibration_details = _load_intrinsics(
                seq_path, frame_timestamps, args.stream_label, original_hw, args.target_size, return_details=True
            )
            device_camera_pose = np.eye(4, dtype=np.float32)
        camera_pose_world = np.matmul(ego_motion_gt, device_camera_pose[None, ...])
        
        # 4. 写入 HDF5 字典 Schema.  Commit only after every dataset and
        # optional debug artifact has succeeded; interrupted jobs therefore
        # leave an explicit .partial.h5 instead of a misleading final file.
        if partial_h5_path.exists():
            partial_h5_path.unlink()
        with h5py.File(partial_h5_path, "w") as f:
            f.attrs["episode_id"] = f"adt_{seq_path.name}"
            f.attrs["source_dataset"] = "ADT"
            f.attrs["source_sequence"] = seq_path.name
            f.attrs["source_raw_dir"] = str(seq_path)
            f.attrs["metadata"] = json.dumps(metadata, ensure_ascii=False)
            f.attrs["rgb_source"] = rgb_source
            f.attrs["depth_source"] = depth_source
            f.attrs["depth_alignment_schema"] = DEPTH_ALIGNMENT_SCHEMA_VERSION
            f.attrs["depth_alignment_method"] = depth_alignment["method"]
            f.attrs["depth_alignment_max_delta_ms"] = float(args.max_time_delta_ms)
            f.attrs["depth_alignment_valid_fraction"] = float(np.mean(depth_alignment["valid"]))
            f.attrs["trajectory_alignment_max_delta_ms"] = float(args.max_time_delta_ms)
            f.attrs["trajectory_alignment_valid_fraction"] = float(np.mean(pose_valid))
            f.attrs["depth_normal_pointcloud_sources"] = json.dumps({
                "depth": depth_source,
                "normal": normal_source,
                "point_cloud": point_cloud_source,
                "siglip_features": siglip_source,
                "mixed": depth_source != "pi3",
            }, ensure_ascii=False)
            f.attrs["learned_features_status"] = (
                "placeholder_zero_skip_learned_features"
                if args.skip_learned_features else "computed"
            )
            f.attrs["trajectory_source"] = trajectory["path"]
            f.attrs["intrinsics_source"] = intrinsics_source
            f.attrs["calibration_schema"] = CALIBRATION_SCHEMA_VERSION
            f.attrs["calibration_details"] = json.dumps(calibration_details, ensure_ascii=False)
            f.attrs["calibration_projection_model"] = calibration_details["projection_model"]
            f.attrs["calibration_intrinsics_quality"] = calibration_details["intrinsics_quality"]
            f.attrs["canonical_undistort_applied"] = bool(official_adt is not None)
            f.attrs["canonical_calibration_schema"] = (
                ADT_CANONICAL_CALIBRATION_VERSION if official_adt is not None else ""
            )
            f.attrs["image_rotation"] = args.adt_image_rotation if official_adt is not None else "none"
            f.attrs["bbox_boundary_transform"] = (
                f"dense_edge_sampling_step_{args.bbox_boundary_step_px:g}_raw_px"
                if official_adt is not None else "resize_only"
            )
            f.attrs["bbox_coordinate_system"] = (
                "canonical_linear_rectified_pixels"
                if official_adt is not None else "resized_source_pixels"
            )
            f.attrs["stream_label"] = args.stream_label
            f.attrs["original_height"] = int(original_hw[0])
            f.attrs["original_width"] = int(original_hw[1])
            f.attrs["processed_height"] = int(args.target_size)
            f.attrs["processed_width"] = int(args.target_size)
            f.attrs["frame_stride"] = int(args.frame_stride)
            f.attrs["feature_batch_size"] = int(args.feature_batch_size)
            f.attrs["sampled_frame_count"] = int(T)
            
            frames_grp = f.create_group("frames")
            frames_grp.create_dataset("rgb", data=rgb_np, compression="gzip")
            frames_grp.create_dataset("depth", data=depth_np, compression="gzip")
            frames_grp.create_dataset("depth_valid_mask", data=depth_valid_mask, compression="gzip")
            frames_grp.create_dataset("normal", data=normal_np, compression="gzip")
            frames_grp.create_dataset("point_cloud", data=point_cloud_np, compression="gzip")
            
            f.create_dataset("timestamps_ns", data=frame_timestamps, compression="gzip")
            f.create_dataset("ego_motion", data=ego_motion_gt, compression="gzip")
            f.create_dataset("camera_pose_world", data=camera_pose_world, compression="gzip")
            f.create_dataset("camera_extrinsics_device_camera", data=device_camera_pose, compression="gzip")
            f.create_dataset("trajectory_quality", data=trajectory_quality, compression="gzip")
            f.create_dataset("trajectory_alignment_valid", data=pose_valid, compression="gzip")
            f.create_dataset("trajectory_alignment_delta_ns", data=pose_delta_ns, compression="gzip")
            f.create_dataset("cam_intrinsics", data=cam_intrinsics, compression="gzip")
            f.create_dataset("cam_intrinsics_valid", data=np.full((T,), calibration_details["intrinsics_valid"], dtype=np.bool_), compression="gzip")
            f.create_dataset("depth_alignment_valid", data=np.asarray(depth_alignment["valid"], dtype=np.bool_), compression="gzip")
            f.create_dataset("depth_alignment_delta_ns", data=np.asarray(depth_alignment["delta_ns"], dtype=np.int64), compression="gzip")
            f.create_dataset("calibration_projection_params", data=np.asarray(calibration_details["projection_params_padded"], dtype=np.float32), compression="gzip")
            f.create_dataset("pi3_cam_intrinsics", data=pi3_intrinsics_np, compression="gzip")
            f.create_dataset("siglip_features", data=siglip_features, compression="gzip")
            
            # ADT 有精确的 3D bounding box GT
            gt_grp = f.create_group("gt_instances_evaluation_only")
            gt_grp.create_dataset("3d_bboxes", data=gt_3d["3d_bboxes"], compression="gzip")
            gt_grp.create_dataset("3d_bbox_valid", data=gt_3d["3d_bbox_valid"], compression="gzip")
            gt_grp.create_dataset("object_poses_world", data=gt_3d["object_poses_world"], compression="gzip")
            gt_grp.create_dataset("2d_bboxes_xyxy_visibility", data=gt_2d, compression="gzip")
            gt_grp.create_dataset("2d_bboxes_resized_xyxy_visibility", data=gt_2d_resized, compression="gzip")
            gt_grp.create_dataset("2d_bboxes_rectified_xyxy_visibility", data=gt_2d_resized, compression="gzip")
            gt_grp.create_dataset("2d_bbox_valid", data=gt_2d_valid, compression="gzip")
            gt_grp.create_dataset("2d_bbox_geometry_valid", data=gt_2d_geometry_valid, compression="gzip")
            _save_string_dataset(gt_grp, "object_uids", gt_3d["object_uids"])
            _save_string_dataset(gt_grp, "text_labels", gt_3d["text_labels"])
            _save_string_dataset(gt_grp, "instance_names", gt_3d["instance_names"])

        if args.save_debug_results:
            debug_root = Path(args.debug_out_dir) if args.debug_out_dir else Path(args.out_dir) / "debug"
            _save_debug_sequence(
                debug_root / seq_path.name,
                rgb_np, depth_np, normal_np,
                gt_2d_resized[..., :4], gt_2d_geometry_valid, gt_3d["text_labels"],
                cam_intrinsics, ego_motion_gt, camera_pose_world,
                frame_timestamps, depth_valid_mask, args.debug_max_frames,
            )
        os.replace(partial_h5_path, h5_path)
        print(f"Saved {h5_path}")

if __name__ == "__main__":
    process_adt()
