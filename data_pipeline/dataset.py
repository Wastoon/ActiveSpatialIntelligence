import os
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

class EmbodiedSpatialDataset(Dataset):
    def __init__(
        self,
        h5_path,
        is_training=True,
        target_size=(64, 64),
        sequence_length=1,
        frame_stride=1,
        index_all_frames=False,
        require_intrinsics=False,
        max_robot_action_dim=128,
    ):
        if os.path.isdir(h5_path):
            self.files = []
            for root, _dirs, files in os.walk(h5_path):
                for filename in files:
                    if filename.endswith(".h5"):
                        self.files.append(os.path.join(root, filename))
            self.files.sort()
        elif os.path.isfile(h5_path):
            self.files = [h5_path]
        else:
            raise FileNotFoundError(f"HDF5 path does not exist: {h5_path}")

        self.is_training = is_training
        self.target_size = target_size
        self.sequence_length = int(sequence_length)
        self.frame_stride = int(frame_stride)
        self.index_all_frames = index_all_frames
        self.require_intrinsics = require_intrinsics
        self.max_robot_action_dim = int(max_robot_action_dim)
        if self.sequence_length < 1:
            raise ValueError("sequence_length must be >= 1")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be >= 1")
        if self.max_robot_action_dim < 1:
            raise ValueError("max_robot_action_dim must be >= 1")
        self.samples = self._build_index()

    def _build_index(self):
        samples = []
        for file_path in self.files:
            with h5py.File(file_path, "r") as f:
                if "frames" in f:
                    samples.extend(self._episode_samples(file_path, None, f))
                    continue

                episode_keys = [
                    key for key in f.keys()
                    if isinstance(f[key], h5py.Group) and (
                        "frames" in f[key] or "rgb" in f[key]
                    )
                ]
                for key in sorted(episode_keys):
                    samples.extend(self._episode_samples(file_path, key, f[key]))

        if not samples:
            raise ValueError(
                "No episodes found. Expected root-level 'frames' group or "
                "episode groups containing either 'frames' or legacy 'rgb' datasets."
            )
        return samples

    def _episode_samples(self, file_path, episode_key, root):
        frame_count = self._frame_count(root)
        needed = 1 + (self.sequence_length - 1) * self.frame_stride
        if frame_count < needed:
            return []

        if not self.index_all_frames:
            starts = [0]
        else:
            starts = range(0, frame_count - needed + 1)
        # A sequence may end on a terminal/last step, but must never contain
        # one before its final step. This also protects truncated exports.
        boundary = None
        for name in ("is_last", "is_terminal"):
            if name in root:
                values = np.asarray(root[name][()], dtype=np.bool_).reshape(-1)
                boundary = values if boundary is None else (boundary | values)
        valid = []
        for start in starts:
            indices = start + np.arange(needed) * self.frame_stride
            if boundary is not None and np.any(boundary[indices[:-1]]):
                continue
            valid.append((file_path, episode_key, start))
        return valid

    def _frame_count(self, root):
        if "frames" in root and "rgb" in root["frames"]:
            return int(root["frames"]["rgb"].shape[0])
        if "rgb" in root:
            return int(root["rgb"].shape[0])
        raise KeyError("Missing required dataset 'frames/rgb' or legacy 'rgb'")

    def __len__(self):
        return len(self.samples)

    def _read_array(self, root, path, legacy_name=None):
        cur = root
        for part in path.split("/"):
            if part not in cur:
                if legacy_name is not None and legacy_name in root:
                    return root[legacy_name][()]
                raise KeyError(f"Missing required dataset '{path}'")
            cur = cur[part]
        return cur[()]

    def _get_dataset(self, root, path, legacy_name=None):
        cur = root
        for part in path.split("/"):
            if part not in cur:
                if legacy_name is not None and legacy_name in root:
                    return root[legacy_name]
                raise KeyError(f"Missing required dataset '{path}'")
            cur = cur[part]
        return cur

    def _read_frames(self, root, path, start_idx, legacy_name=None):
        dataset = self._get_dataset(root, path, legacy_name)
        frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
        if self.sequence_length == 1:
            return dataset[int(frame_indices[0])]
        return dataset[frame_indices]

    def _read_optional_frames(self, root, path, start_idx):
        """Read an optional frame-aligned dataset without hiding schema errors."""
        cur = root
        for part in path.split("/"):
            if part not in cur:
                return None
            cur = cur[part]
        frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
        if self.sequence_length == 1:
            return cur[int(frame_indices[0])]
        return cur[frame_indices]

    def _resize_tensor(self, tensor):
        if tensor.dim() == 3:
            return F.interpolate(
                tensor.unsqueeze(0), size=self.target_size, mode='bilinear', align_corners=False
            ).squeeze(0)
        if tensor.dim() == 4:
            return F.interpolate(tensor, size=self.target_size, mode='bilinear', align_corners=False)
        raise ValueError(f"Expected CHW or TCHW tensor, got shape {tuple(tensor.shape)}")

    def _resize_mask(self, tensor):
        """Resize [H,W], [1,H,W], or [T,H,W]/[T,1,H,W] masks with nearest."""
        if tensor.dim() == 2:
            tensor = tensor.unsqueeze(0).unsqueeze(0)
            return F.interpolate(tensor.float(), size=self.target_size, mode="nearest").squeeze(0).bool()
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(1)
            return F.interpolate(tensor.float(), size=self.target_size, mode="nearest").squeeze(1).bool()
        if tensor.dim() == 4:
            return F.interpolate(tensor.float(), size=self.target_size, mode="nearest").bool()
        raise ValueError(f"Expected HW, CHW, THW, or TCHW mask, got shape {tuple(tensor.shape)}")

    def _expand_depth_channels(self, depth):
        if depth.dim() == 3 and depth.shape[0] == 1:
            return depth.repeat(3, 1, 1)
        if depth.dim() == 4 and depth.shape[1] == 1:
            return depth.repeat(1, 3, 1, 1)
        return depth

    def _scale_intrinsics(self, intrinsics, original_hw):
        orig_h, orig_w = original_hw
        target_h, target_w = self.target_size
        scaled = intrinsics.clone()
        scale_x = float(target_w) / float(orig_w)
        scale_y = float(target_h) / float(orig_h)
        if scaled.dim() == 2:
            scaled[0, 0] *= scale_x
            scaled[0, 2] *= scale_x
            scaled[1, 1] *= scale_y
            scaled[1, 2] *= scale_y
        elif scaled.dim() == 3:
            scaled[:, 0, 0] *= scale_x
            scaled[:, 0, 2] *= scale_x
            scaled[:, 1, 1] *= scale_y
            scaled[:, 1, 2] *= scale_y
        else:
            raise ValueError(f"Expected intrinsics shape [3,3] or [T,3,3], got {tuple(scaled.shape)}")
        return scaled

    def _read_matrix_sequence(self, root, name, start_idx, default_matrix=None, required=True):
        frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
        if name in root:
            data = root[name][()]
            if self.sequence_length == 1:
                return torch.from_numpy(data[int(frame_indices[0])]).float(), True
            return torch.from_numpy(data[frame_indices]).float(), True

        if required or (self.require_intrinsics and name == "cam_intrinsics"):
            raise KeyError(f"Missing required dataset '{name}'")
        if default_matrix is None:
            raise KeyError(f"Missing required dataset '{name}'")
        if self.sequence_length == 1:
            return default_matrix.clone(), False
        return default_matrix.unsqueeze(0).repeat(self.sequence_length, 1, 1), False

    def _read_optional_sequence(self, root, name, start_idx, default_value, dtype=np.float32):
        frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
        if name in root:
            dataset = root[name]
            data = dataset[int(frame_indices[0])] if self.sequence_length == 1 else dataset[frame_indices]
            return torch.as_tensor(np.asarray(data), dtype=getattr(torch, np.dtype(dtype).name)), True

        shape = () if self.sequence_length == 1 else (self.sequence_length,)
        return torch.full(shape, default_value, dtype=getattr(torch, np.dtype(dtype).name)), False

    def _read_robot_action(self, root, start_idx):
        frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
        shape = (self.max_robot_action_dim,) if self.sequence_length == 1 else (self.sequence_length, self.max_robot_action_dim)
        padded = torch.zeros(shape, dtype=torch.float32)
        mask = torch.zeros(shape, dtype=torch.bool)

        if "robot_action" not in root:
            return padded, mask, torch.tensor(0, dtype=torch.long), False

        dataset = root["robot_action"]
        data = dataset[int(frame_indices[0])] if self.sequence_length == 1 else dataset[frame_indices]
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if self.sequence_length > 1 and arr.ndim == 1:
            arr = arr.reshape(self.sequence_length, 1)
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1) if self.sequence_length > 1 else arr.reshape(-1)

        action_dim = int(arr.shape[-1]) if arr.size > 0 else 0
        copy_dim = min(action_dim, self.max_robot_action_dim)
        if copy_dim > 0:
            if self.sequence_length == 1:
                padded[:copy_dim] = torch.from_numpy(arr[:copy_dim]).float()
                mask[:copy_dim] = True
            else:
                padded[:, :copy_dim] = torch.from_numpy(arr[:, :copy_dim]).float()
                mask[:, :copy_dim] = True
        return padded, mask, torch.tensor(action_dim, dtype=torch.long), action_dim > 0

    def _read_string_sequence(self, root, name, start_idx):
        frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
        if name not in root:
            if self.sequence_length == 1:
                return ""
            return [""] * self.sequence_length

        dataset = root[name]
        data = dataset[int(frame_indices[0])] if self.sequence_length == 1 else dataset[frame_indices]

        def decode(value):
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace")
            return str(value)

        if self.sequence_length == 1:
            return decode(data)
        return [decode(value) for value in data]

    def _attrs_as_strings(self, root):
        attrs = {}
        for key in (
            "source_dataset",
            "source_version",
            "source_split",
            "image_key",
            "language_key",
            "state_key",
            "action_schema",
            "reward_source",
            "discount_source",
            "is_first_source",
            "is_last_source",
            "is_terminal_source",
        ):
            value = root.attrs.get(key, "")
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="replace")
            attrs[key] = str(value)
        return attrs

    def __getitem__(self, idx):
        file_path, episode_key, start_idx = self.samples[idx]
        with h5py.File(file_path, 'r') as f:
            root = f if episode_key is None else f[episode_key]
            episode_id = root.attrs.get("episode_id", episode_key or os.path.splitext(os.path.basename(file_path))[0])

            frame_indices = start_idx + np.arange(self.sequence_length) * self.frame_stride
            rgb = torch.from_numpy(self._read_frames(root, "frames/rgb", start_idx, "rgb")).float()
            depth = torch.from_numpy(self._read_frames(root, "frames/depth", start_idx, "depth")).float()
            normal = torch.from_numpy(self._read_frames(root, "frames/normal", start_idx, "normal")).float()
            siglip = torch.from_numpy(self._read_frames(root, "siglip_features", start_idx)).float()
            depth_valid_raw = self._read_optional_frames(root, "frames/depth_valid_mask", start_idx)
            original_hw = tuple(rgb.shape[-2:])
            
            # 统一将各种分辨率的数据 Resize 到 target_size (64x64)
            rgb = self._resize_tensor(rgb)
            depth = self._resize_tensor(depth)
            normal = self._resize_tensor(normal)
            siglip = self._resize_tensor(siglip)
            depth_valid_mask = None
            if depth_valid_raw is not None:
                depth_valid_mask = self._resize_mask(torch.as_tensor(np.asarray(depth_valid_raw)))
                if self.sequence_length > 1 and depth_valid_mask.dim() == 3:
                    depth_valid_mask = depth_valid_mask.unsqueeze(1)
            
            # 统一深度通道维度：1 通道补齐到 3 通道 (对应 RVQ Engine 的 feature_projection 维度要求 774 = 768+3+3)
            depth = self._expand_depth_channels(depth)
            
            # ADT stores ego_motion as world<-device.  For metric object
            # memory we need the calibrated world<-camera pose instead.
            # Keep ego_motion in the public sample for compatibility, but
            # prefer camera_pose_world whenever it is available.
            ego_motion, has_real_ego_motion = self._read_matrix_sequence(
                root, "ego_motion", start_idx, required=True
            )
            if "camera_pose_world" in root:
                cam_pose, has_real_pose = self._read_matrix_sequence(
                    root, "camera_pose_world", start_idx, required=False
                )
            else:
                # Legacy/OXE files only expose ego_motion. Preserve their
                # behavior without passing a [T,4,4] sequence as a default
                # single-frame matrix to _read_matrix_sequence.
                cam_pose = ego_motion.clone()
                has_real_pose = False
            
            default_intrinsics = torch.tensor(
                [[50.0, 0.0, self.target_size[1] / 2.0],
                 [0.0, 50.0, self.target_size[0] / 2.0],
                 [0.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
            cam_intrinsics, has_real_intrinsics = self._read_matrix_sequence(
                root, "cam_intrinsics", start_idx, default_intrinsics, required=False
            )
            if has_real_intrinsics:
                cam_intrinsics = self._scale_intrinsics(cam_intrinsics, original_hw)

            robot_action, robot_action_mask, robot_action_dim, has_robot_action = self._read_robot_action(
                root, start_idx
            )
            robot_state, has_robot_state = self._read_optional_sequence(root, "robot_state", start_idx, 0.0, np.float32)
            reward, has_reward = self._read_optional_sequence(root, "reward", start_idx, 0.0, np.float32)
            discount, has_discount = self._read_optional_sequence(root, "discount", start_idx, 1.0, np.float32)
            is_first, has_is_first = self._read_optional_sequence(root, "is_first", start_idx, False, np.bool_)
            is_last, has_is_last = self._read_optional_sequence(root, "is_last", start_idx, False, np.bool_)
            is_terminal, has_is_terminal = self._read_optional_sequence(root, "is_terminal", start_idx, False, np.bool_)
            reward_valid, has_reward_valid = self._read_optional_sequence(root, "reward_valid", start_idx, False, np.bool_)
            discount_valid, has_discount_valid = self._read_optional_sequence(root, "discount_valid", start_idx, False, np.bool_)
            is_last_valid, has_is_last_valid = self._read_optional_sequence(root, "is_last_valid", start_idx, False, np.bool_)
            is_terminal_valid, has_is_terminal_valid = self._read_optional_sequence(root, "is_terminal_valid", start_idx, False, np.bool_)
            truncated, has_truncated = self._read_optional_sequence(root, "truncated", start_idx, False, np.bool_)
            language_instruction = self._read_string_sequence(root, "language_instruction", start_idx)
            attrs = self._attrs_as_strings(root)

            return {
                "episode_id": str(episode_id),
                "frame_indices": torch.as_tensor(frame_indices, dtype=torch.long),
                "frames": {
                    "rgb": rgb,
                    "depth": depth,
                    "normal": normal,
                    **({"depth_valid_mask": depth_valid_mask} if depth_valid_mask is not None else {}),
                },
                "siglip_features": siglip,
                "cam_pose": cam_pose,
                "camera_pose_world": cam_pose,
                "ego_motion": ego_motion,
                "has_real_ego_motion": has_real_ego_motion,
                "cam_intrinsics": cam_intrinsics,
                "has_real_pose": has_real_pose,
                "has_real_intrinsics": has_real_intrinsics,
                "robot_action": robot_action,
                "robot_action_mask": robot_action_mask,
                "robot_action_dim": robot_action_dim,
                "has_robot_action": has_robot_action,
                "robot_state": robot_state.float(),
                "has_robot_state": has_robot_state,
                "reward": reward.float(),
                "discount": discount.float(),
                "is_first": is_first.bool(),
                "is_last": is_last.bool(),
                "is_terminal": is_terminal.bool(),
                "has_reward": has_reward,
                "reward_valid": reward_valid.bool(),
                "has_reward_valid": has_reward_valid,
                "has_discount": has_discount,
                "has_is_first": has_is_first,
                "has_is_last": has_is_last,
                "has_is_terminal": has_is_terminal,
                "discount_valid": discount_valid.bool(),
                "is_last_valid": is_last_valid.bool(),
                "is_terminal_valid": is_terminal_valid.bool(),
                "truncated": truncated.bool(),
                "language_instruction": language_instruction,
                "source_dataset": attrs["source_dataset"],
                "source_version": attrs["source_version"],
                "source_split": attrs["source_split"],
                "image_key": attrs["image_key"],
                "language_key": attrs["language_key"],
                "state_key": attrs["state_key"],
                "action_schema": attrs["action_schema"],
                "reward_source": attrs["reward_source"],
                "discount_source": attrs["discount_source"],
                "is_first_source": attrs["is_first_source"],
                "is_last_source": attrs["is_last_source"],
                "is_terminal_source": attrs["is_terminal_source"],
                "source_path": file_path
            }

    def close(self):
        """Kept for compatibility with training scripts; files are opened per item."""
        return None
