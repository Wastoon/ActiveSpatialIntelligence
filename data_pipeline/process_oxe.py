import os
import h5py
import argparse
import io
from tqdm import tqdm
from PIL import Image
import numpy as np
import json

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_KEY_PRIORITY = (
    "steps/observation/image",
    "steps/observation/rgb",
    "steps/observation/front_rgb",
    "steps/observation/agentview_rgb",
    "steps/observation/rgb_static",
    "steps/observation/exterior_image_1_left",
    "steps/observation/exterior_image_2_left",
)

LANGUAGE_KEY_PRIORITY = (
    "steps/language_instruction",
    "steps/observation/language_instruction",
    "steps/observation/natural_language_instruction",
    "steps/observation/instruction",
    "language_instruction",
)

LANGUAGE_EMBEDDING_KEYS = (
    "steps/language_embedding",
    "steps/observation/language_embedding",
    "steps/observation/natural_language_embedding",
)

STATE_KEY_PRIORITY = (
    "steps/observation/state",
    "steps/observation/proprio",
    "steps/observation/robot_state",
)

ACTION_SPLIT_KEYS = (
    "steps/action/world_vector",
    "steps/action/rotation_delta",
    "steps/action/open_gripper",
    "steps/action/gripper_closedness_action",
    "steps/action/terminate_episode",
    "steps/action/future/xyz_residual",
    "steps/action/future/axis_angle_residual",
    "steps/action/future/target_close",
)

def parse_args():
    parser = argparse.ArgumentParser(description="Process Open X-Embodiment (OXE) dataset into Unified HDF5 Schema")
    parser.add_argument("--raw_dir", type=str, required=True, help="Path to OXE TFRecord directory")
    parser.add_argument("--out_dir", type=str, default=os.path.join(REPO_ROOT, "assets", "h5_data"), help="Output directory for HDF5 files")
    parser.add_argument("--max_episodes", type=int, default=10, help="Maximum number of episodes to process")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum frames per episode after TFRecord decoding")
    parser.add_argument("--split", type=str, default="train", choices=["train", "test", "val", "validation", "all"], help="TFRecord split to process")
    parser.add_argument("--max_tfrecord_files", type=int, default=None, help="Limit number of TFRecord shards for smoke processing")
    parser.add_argument("--target_size", type=int, default=224, help="Square image size used for Pi3/SigLIP preprocessing")
    parser.add_argument("--skip_existing", action="store_true", help="Skip output episodes that already exist")
    parser.add_argument("--dry_run_schema", action="store_true", help="Inspect the first episode schema without running Pi3/SigLIP")
    parser.add_argument('--save_internal_result', action='store_true', help="Save intermediate visualizations")
    return parser.parse_args()


def _validate_target_size(target_size):
    if target_size % 14 != 0:
        raise ValueError(
            f"target_size={target_size} is incompatible with Pi3/DINO patch size 14. "
            "Use a multiple of 14, e.g. 70, 140, or 224."
        )


def _require_tensorflow():
    import tensorflow as tf

    return tf


def _dataset_name(raw_dir):
    return os.path.basename(os.path.dirname(os.path.normpath(raw_dir)))


def _dataset_version(raw_dir):
    return os.path.basename(os.path.normpath(raw_dir))


def _find_tfrecord_files(raw_dir, split, max_files=None):
    files = [
        os.path.join(raw_dir, f)
        for f in os.listdir(raw_dir)
        if ".tfrecord" in f
    ]
    if split != "all":
        split_files = [f for f in files if f"-{split}.tfrecord" in os.path.basename(f)]
        files = split_files
    files.sort()
    if max_files is not None:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No TFRecord files found in {raw_dir} for split={split}")
    return files


def _feature_keys(example):
    return set(example.features.feature.keys())


def _bytes_values(example, key):
    if key not in example.features.feature:
        return []
    return list(example.features.feature[key].bytes_list.value)


def _numeric_values(example, key):
    if key not in example.features.feature:
        return np.asarray([], dtype=np.float32)
    feature = example.features.feature[key]
    if len(feature.float_list.value) > 0:
        return np.asarray(feature.float_list.value, dtype=np.float32)
    if len(feature.int64_list.value) > 0:
        return np.asarray(feature.int64_list.value, dtype=np.float32)
    return np.asarray([], dtype=np.float32)


def _is_image_payload(payload):
    try:
        Image.open(io.BytesIO(payload)).verify()
        return True
    except Exception:
        return False


def _image_candidates(example):
    candidates = []
    for key in _feature_keys(example):
        values = _bytes_values(example, key)
        if not values:
            continue
        leaf = key.rsplit("/", 1)[-1].lower()
        if not any(marker in leaf for marker in ("image", "rgb")):
            continue
        if _is_image_payload(values[0]):
            candidates.append(key)
    return sorted(candidates)


def _select_image_key(example):
    for key in IMAGE_KEY_PRIORITY:
        values = _bytes_values(example, key)
        if values and _is_image_payload(values[0]):
            return key
    candidates = _image_candidates(example)
    if not candidates:
        raise KeyError("No decodable image/rgb bytes field found in OXE episode")

    def score(key):
        lower = key.lower()
        penalty = 0
        for bad in ("wrist", "depth", "mask", "segmentation"):
            if bad in lower:
                penalty += 10
        if "front" in lower or "static" in lower or "agentview" in lower:
            penalty -= 2
        return penalty, key

    return sorted(candidates, key=score)[0]


def _decode_strings(values):
    decoded = []
    for value in values:
        if isinstance(value, bytes):
            decoded.append(value.decode("utf-8", errors="replace"))
        else:
            decoded.append(str(value))
    return decoded


def _decode_int_string_matrix(values, length):
    if values.size == 0 or length <= 0 or values.size % length != 0:
        return None
    matrix = values.astype(np.int64).reshape(length, values.size // length)
    strings = []
    for row in matrix:
        chars = [int(v) for v in row if int(v) != 0]
        try:
            strings.append(bytes(chars).decode("utf-8", errors="replace").strip())
        except ValueError:
            return None
    return strings


def _read_step_strings(example, keys, length):
    for key in keys:
        values = _bytes_values(example, key)
        if values:
            strings = _decode_strings(values)
        else:
            numeric_values = _numeric_values(example, key)
            strings = _decode_int_string_matrix(numeric_values, length)
            if strings is None:
                continue
        if len(strings) == length:
            return strings, key
        if len(strings) == 1:
            return strings * length, key
        if len(strings) > length:
            return strings[:length], key
        return strings + [strings[-1]] * (length - len(strings)), key
    return [""] * length, ""


def _matrix_from_feature(example, key, length):
    values = _numeric_values(example, key)
    if values.size == 0:
        return None
    if values.size == length:
        return values.reshape(length, 1).astype(np.float32)
    if values.size % length == 0:
        return values.reshape(length, values.size // length).astype(np.float32)
    return None


def _vector_from_feature(example, key, length, default, dtype=np.float32):
    matrix = _matrix_from_feature(example, key, length)
    if matrix is None:
        return np.asarray(default, dtype=dtype)
    return matrix.reshape(length).astype(dtype) if matrix.shape[1] == 1 else matrix.astype(dtype)


def _extract_robot_action(example, length):
    flat = _matrix_from_feature(example, "steps/action", length)
    if flat is not None:
        return flat, {
            "type": "flat",
            "source_keys": ["steps/action"],
            "dim": int(flat.shape[1]),
        }

    chunks = []
    parts = []
    for key in ACTION_SPLIT_KEYS:
        arr = _matrix_from_feature(example, key, length)
        if arr is None:
            continue
        chunks.append(arr)
        parts.append({"key": key, "start": sum(c.shape[1] for c in chunks[:-1]), "dim": int(arr.shape[1])})

    if chunks:
        action = np.concatenate(chunks, axis=-1).astype(np.float32)
        return action, {
            "type": "split_concat",
            "source_keys": [p["key"] for p in parts],
            "parts": parts,
            "dim": int(action.shape[1]),
        }

    return np.zeros((length, 0), dtype=np.float32), {
        "type": "missing",
        "source_keys": [],
        "dim": 0,
    }


def _extract_first_available_matrix(example, keys, length):
    for key in keys:
        matrix = _matrix_from_feature(example, key, length)
        if matrix is not None:
            return matrix, key
    return None, ""


def _schema_summary(example):
    keys = sorted(_feature_keys(example))
    image_keys = _image_candidates(example)
    image_key = _select_image_key(example) if image_keys else ""
    length = len(_bytes_values(example, image_key)) if image_key else 0
    action, action_schema = _extract_robot_action(example, length) if length > 0 else (None, {})
    language, language_key = _read_step_strings(example, LANGUAGE_KEY_PRIORITY, length) if length > 0 else ([], "")
    state, state_key = _extract_first_available_matrix(example, STATE_KEY_PRIORITY, length) if length > 0 else (None, "")
    return {
        "num_feature_keys": len(keys),
        "image_key": image_key,
        "available_image_keys": image_keys,
        "num_steps": length,
        "action_schema": action_schema,
        "state_key": state_key,
        "state_dim": 0 if state is None else int(state.shape[1]),
        "language_key": language_key,
        "has_language": any(language),
        "has_reward": "steps/reward" in keys,
        "has_discount": "steps/discount" in keys,
        "has_terminal": "steps/is_terminal" in keys,
        "first_30_keys": keys[:30],
    }


def _write_string_dataset(root, name, values):
    string_dtype = h5py.string_dtype(encoding="utf-8")
    root.create_dataset(name, data=np.asarray(values, dtype=object), dtype=string_dtype)


def _slice_rows(values, indices):
    if values is None:
        return None
    return values[np.asarray(indices, dtype=np.int64)]


def _write_optional_language_embedding(root, example, full_length, selected_indices=None):
    for key in LANGUAGE_EMBEDDING_KEYS:
        matrix = _matrix_from_feature(example, key, full_length)
        if matrix is not None:
            if selected_indices is not None:
                matrix = _slice_rows(matrix, selected_indices)
            root.create_dataset("language_embedding", data=matrix, compression="gzip")
            root.attrs["language_embedding_key"] = key
            return
    root.attrs["language_embedding_key"] = ""


def _pil_to_chw_float(image):
    arr = np.asarray(image, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr.transpose(2, 0, 1)


def _read_bool_vector(example, key, length, default_value=False):
    default = np.full((length,), bool(default_value), dtype=np.bool_)
    values = _numeric_values(example, key)
    if values.size == 0:
        return default
    if values.size == length:
        return values.astype(bool)
    if values.size > length:
        return values[:length].astype(bool)
    padded = default.copy()
    padded[: values.size] = values.astype(bool)
    return padded


def _read_float_vector(example, key, length, default_value=0.0):
    default = np.full((length,), float(default_value), dtype=np.float32)
    values = _numeric_values(example, key)
    if values.size == 0:
        return default
    if values.size == length:
        return values.astype(np.float32)
    if values.size > length:
        return values[:length].astype(np.float32)
    padded = default.copy()
    padded[: values.size] = values.astype(np.float32)
    return padded


def _episode_output_path(args, dataset_name, processed_count):
    return os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}.h5")


def process_oxe():
    """
    处理 Open X-Embodiment (OXE) 数据集 (如 bridge)
    将 raw tfrecord 解析为 GSBS-Agent 需要的格式。
    """
    args = parse_args()
    if not args.dry_run_schema:
        _validate_target_size(args.target_size)
    os.makedirs(args.out_dir, exist_ok=True)

    dataset_name = _dataset_name(args.raw_dir)
    dataset_version = _dataset_version(args.raw_dir)
    tfrecord_files = _find_tfrecord_files(args.raw_dir, args.split, args.max_tfrecord_files)
    print(f"Found {len(tfrecord_files)} TFRecord files for {dataset_name}/{dataset_version} split={args.split}")
    input_shard_names = [os.path.basename(path) for path in tfrecord_files]

    if args.dry_run_schema:
        tf = _require_tensorflow()
        dataset = tf.data.TFRecordDataset(tfrecord_files)
        for raw_record in dataset.take(1):
            example = tf.train.Example()
            example.ParseFromString(raw_record.numpy())
            print(json.dumps(_schema_summary(example), indent=2, ensure_ascii=False))
            return
        raise RuntimeError("No records available for schema dry run")

    import torch
    if args.save_internal_result:
        import cv2
    else:
        cv2 = None
    try:
        from data_pipeline.siglip2_wrapper import SigLIP2FeatureExtractor
        from data_pipeline.pi3_wrapper import Pi3GeometryExtractor
        from data_pipeline.save_ply import save_point_cloud_to_ply
    except ImportError:
        from siglip2_wrapper import SigLIP2FeatureExtractor
        from pi3_wrapper import Pi3GeometryExtractor
        from save_ply import save_point_cloud_to_ply

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Extractors on {device}...")
    siglip = SigLIP2FeatureExtractor(device=device)
    pi3 = Pi3GeometryExtractor(device=device)

    tf = _require_tensorflow()

    # Limit TF memory growth to prevent it from eating all GPU memory needed by PyTorch.
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("TF memory growth set to True")
        except RuntimeError as e:
            print(f"Error setting TF memory growth: {e}")

    dataset = tf.data.TFRecordDataset(tfrecord_files)
    
    processed_count = 0
    
    for raw_record in tqdm(dataset, desc="Processing OXE Episodes", total=args.max_episodes):
        if processed_count >= args.max_episodes:
            break
            
        example = tf.train.Example()
        example.ParseFromString(raw_record.numpy())
        
        # Parse the best available egocentric/static RGB stream. OXE datasets
        # expose heterogeneous camera names, so the selected key is persisted.
        try:
            image_key = _select_image_key(example)
        except KeyError as exc:
            print(f"Skipping episode without usable image field: {exc}")
            continue

        all_image_bytes = _bytes_values(example, image_key)
        full_T = len(all_image_bytes)
        if full_T == 0:
            continue
        selected_indices = list(range(full_T))
        if args.max_frames is not None:
            selected_indices = selected_indices[: args.max_frames]
        image_bytes_list = [all_image_bytes[i] for i in selected_indices]
        T = len(image_bytes_list)
        if T == 0:
            continue

        h5_path = _episode_output_path(args, dataset_name, processed_count)
        if args.skip_existing and os.path.exists(h5_path):
            processed_count += 1
            continue
            
        # 动态计算目标分辨率，对齐 Pi3 的 load_multimodal_data
        first_img = Image.open(io.BytesIO(image_bytes_list[0])).convert("RGB")
        W_orig, H_orig = first_img.size
        # PIXEL_LIMIT = 255000
        # scale = math.sqrt(PIXEL_LIMIT / (W_orig * H_orig)) if W_orig * H_orig > 0 else 1
        # W_target, H_target = W_orig * scale, H_orig * scale
        # k, m = round(W_target / 14), round(H_target / 14)
        # while (k * 14) * (m * 14) > PIXEL_LIMIT:
        #     if k / m > W_target / H_target:
        #         k -= 1
        #     else:
        #         m -= 1
        TARGET_W, TARGET_H = args.target_size, args.target_size #max(1, k) * 14, max(1, m) * 14
            
        frames = []
        if args.save_internal_result:
            rgb_save_dir = os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}_rgb")
            os.makedirs(rgb_save_dir, exist_ok=True)
            depth_save_dir = os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}_depth")
            os.makedirs(depth_save_dir, exist_ok=True)
            normal_save_dir = os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}_normal")
            os.makedirs(normal_save_dir, exist_ok=True)
            pose_pred_save_dir = os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}_pose_pred")
            os.makedirs(pose_pred_save_dir, exist_ok=True)
            siglip_features_save_dir = os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}_siglip_features")
            os.makedirs(siglip_features_save_dir, exist_ok=True)
            ply_save_dir = os.path.join(args.out_dir, f"oxe_{dataset_name}_ep_{processed_count}_ply")
            os.makedirs(ply_save_dir, exist_ok=True)

            save_rgb = []

        for t, img_bytes in enumerate(image_bytes_list):
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            if args.save_internal_result:
                save_rgb.append(img)
            
            resized_img = img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
            img_tensor = torch.from_numpy(_pil_to_chw_float(resized_img)) # [3, H, W]
            frames.append(img_tensor)
        
        frames = torch.stack(frames) # [T, 3, H, W]
        frames = frames.unsqueeze(0).to(device) # [1, T, 3, H, W]
        
        # 提取特征
        with torch.no_grad():
            print(f"Extracting geometry for {T} frames...")
            depth, normal, pose_pred, point_cloud, world_point_cloud, intrinsics = pi3.extract_geometry(frames, max_frames=4000)
            
            print(f"Extracting SigLIP features for {T} frames...")
            flat_frames = frames.view(T, 3, TARGET_H, TARGET_W)
            siglip_features = siglip.extract_dense_features(flat_frames)
            print("Feature extraction done.")
            
        robot_action_gt, action_schema = _extract_robot_action(example, full_T)
        robot_action_gt = _slice_rows(robot_action_gt, selected_indices)
        robot_state, state_key = _extract_first_available_matrix(example, STATE_KEY_PRIORITY, full_T)
        robot_state = _slice_rows(robot_state, selected_indices)
        has_reward = "steps/reward" in example.features.feature
        has_discount = "steps/discount" in example.features.feature
        has_is_first = "steps/is_first" in example.features.feature
        has_is_last = "steps/is_last" in example.features.feature
        has_is_terminal = "steps/is_terminal" in example.features.feature
        reward = _slice_rows(_read_float_vector(example, "steps/reward", full_T, default_value=0.0), selected_indices)
        discount = _slice_rows(_read_float_vector(example, "steps/discount", full_T, default_value=1.0), selected_indices)
        is_first = _slice_rows(_read_bool_vector(example, "steps/is_first", full_T, default_value=False), selected_indices)
        is_last = _slice_rows(_read_bool_vector(example, "steps/is_last", full_T, default_value=False), selected_indices)
        is_terminal = _slice_rows(_read_bool_vector(example, "steps/is_terminal", full_T, default_value=False), selected_indices)
        if not has_is_first:
            is_first[0] = True
        truncated = selected_indices[-1] < full_T - 1
        if not has_is_last and selected_indices[-1] == full_T - 1:
            is_last[-1] = True
        if truncated:
            # The emitted prefix is an artificial trajectory boundary.  It is
            # not a task terminal, but must not be bootstrapped across.
            is_last[-1] = True
        language_instruction_all, language_key = _read_step_strings(example, LANGUAGE_KEY_PRIORITY, full_T)
        language_instruction = [language_instruction_all[i] for i in selected_indices]

        if args.save_internal_result:
            for t, img in enumerate(save_rgb):
                img.save(os.path.join(rgb_save_dir, f"{processed_count}_{t}.png"))
                
                # depth: [1, H, W] -> [H, W]
                d = depth.squeeze(0)[t].cpu().numpy()
                if d.shape[0] == 1:
                    d = d[0]
                # 归一化到 0-255 保存为可视化的 PNG
                d_normalized = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                cv2.imwrite(os.path.join(depth_save_dir, f"{processed_count}_{t}.png"), d_normalized)
                
                # normal: [3, H, W] -> [H, W, 3]
                n = normal.squeeze(0)[t].cpu().numpy()
                n = np.transpose(n, (1, 2, 0)) # [H, W, 3]
                # 假设 normal 范围是 [-1, 1]，映射到 [0, 255]
                n_normalized = ((n + 1.0) / 2.0 * 255.0).astype(np.uint8)
                # cv2 使用 BGR 格式保存
                n_bgr = cv2.cvtColor(n_normalized, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join(normal_save_dir, f"{processed_count}_{t}.png"), n_bgr)
                
                # pose: [4, 4]
                p = pose_pred.squeeze(0)[t].cpu().numpy()
                with open(os.path.join(pose_pred_save_dir, f"{processed_count}_{t}.json"), "w") as jf:
                    json.dump(p.tolist(), jf)
                
                # siglip_features: siglip_features 直接是 [T, 768, H, W]
                s = siglip_features[t].cpu().numpy()
                np.save(os.path.join(siglip_features_save_dir, f"{processed_count}_{t}.npy"), s)
                
                # 保存为 PLY
                # point_cloud 维度是 [1, T, 3, H, W]，取当前帧并变为 [H, W, 3] 然后展平为 [N, 3]
                pts = point_cloud.squeeze(0)[t].cpu().numpy()
                pts = np.transpose(pts, (1, 2, 0)).reshape(-1, 3)
                # rgb 取自保存的 Image 对象，需要先缩放到与模型输入一致的分辨率
                rgb_resized = img.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
                rgb_array = np.array(rgb_resized).reshape(-1, 3)

                # 保存world_point_cloud 为 PLY
                world_pts = world_point_cloud.squeeze(0)[t].cpu().numpy()
                world_pts = np.transpose(world_pts, (1, 2, 0)).reshape(-1, 3)
                save_point_cloud_to_ply(world_pts, rgb_array, os.path.join(ply_save_dir, f"{processed_count}_{t}_world.ply"))
                
                save_point_cloud_to_ply(pts, rgb_array, os.path.join(ply_save_dir, f"{processed_count}_{t}.ply"))

        with h5py.File(h5_path, "w") as f:
            f.attrs["episode_id"] = f"oxe_{dataset_name}_ep_{processed_count}"
            f.attrs["source_dataset"] = dataset_name
            f.attrs["source_version"] = dataset_version
            f.attrs["source_split"] = args.split
            f.attrs["source_raw_dir"] = args.raw_dir
            f.attrs["input_tfrecord_shards"] = json.dumps(input_shard_names, ensure_ascii=False)
            f.attrs["source_num_steps"] = int(full_T)
            f.attrs["image_key"] = image_key
            f.attrs["language_key"] = language_key
            f.attrs["state_key"] = state_key
            f.attrs["action_schema"] = json.dumps(action_schema, ensure_ascii=False)
            f.attrs["reward_source"] = "oxe:steps/reward" if has_reward else "missing_default_zero"
            f.attrs["discount_source"] = "oxe:steps/discount" if has_discount else "missing_default_one"
            f.attrs["is_first_source"] = "oxe:steps/is_first" if has_is_first else "derived_episode_start"
            f.attrs["is_last_source"] = "oxe:steps/is_last" if has_is_last else "derived_episode_end_or_truncation"
            f.attrs["is_terminal_source"] = "oxe:steps/is_terminal" if has_is_terminal else "missing_default_false"
            f.attrs["truncated"] = bool(truncated)
            f.attrs["original_width"] = int(W_orig)
            f.attrs["original_height"] = int(H_orig)
            f.attrs["processed_width"] = int(TARGET_W)
            f.attrs["processed_height"] = int(TARGET_H)
            
            frames_grp = f.create_group("frames")
            frames_grp.create_dataset("rgb", data=frames.squeeze(0).cpu().numpy(), compression="gzip")
            frames_grp.create_dataset("depth", data=depth.squeeze(0).cpu().numpy(), compression="gzip")
            frames_grp.create_dataset("normal", data=normal.squeeze(0).cpu().numpy(), compression="gzip")
            frames_grp.create_dataset("point_cloud", data=point_cloud.squeeze(0).cpu().numpy(), compression="gzip")
            
            # 使用 Pi3 的相机估计或机器人的末端位姿
            f.create_dataset("ego_motion", data=pose_pred.squeeze(0).cpu().numpy(), compression="gzip")
            
            # 保存相机内参
            f.create_dataset("cam_intrinsics", data=intrinsics.squeeze(0).cpu().numpy(), compression="gzip")
            
            if action_schema.get("dim", 0) > 0:
                f.create_dataset("robot_action", data=robot_action_gt, compression="gzip")
            if robot_state is not None:
                f.create_dataset("robot_state", data=robot_state, compression="gzip")
            f.create_dataset("reward", data=reward, compression="gzip")
            f.create_dataset("discount", data=discount, compression="gzip")
            f.create_dataset("is_first", data=is_first, compression="gzip")
            f.create_dataset("is_last", data=is_last, compression="gzip")
            f.create_dataset("is_terminal", data=is_terminal, compression="gzip")
            f.create_dataset("reward_valid", data=np.full((T,), has_reward, dtype=np.bool_), compression="gzip")
            f.create_dataset("discount_valid", data=np.full((T,), has_discount, dtype=np.bool_), compression="gzip")
            f.create_dataset("is_first_valid", data=np.full((T,), has_is_first, dtype=np.bool_), compression="gzip")
            f.create_dataset("is_last_valid", data=np.full((T,), has_is_last or truncated, dtype=np.bool_), compression="gzip")
            f.create_dataset("is_terminal_valid", data=np.full((T,), has_is_terminal, dtype=np.bool_), compression="gzip")
            f.create_dataset("truncated", data=np.full((T,), truncated, dtype=np.bool_), compression="gzip")
            _write_string_dataset(f, "language_instruction", language_instruction)
            _write_optional_language_embedding(f, example, full_T, selected_indices)
            f.create_dataset("siglip_features", data=siglip_features.cpu().numpy(), compression="gzip")
            
        processed_count += 1
        
    print(f"Successfully processed {processed_count} episodes to {args.out_dir}")

if __name__ == "__main__":
    process_oxe()
