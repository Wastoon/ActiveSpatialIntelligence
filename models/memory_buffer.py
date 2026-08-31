import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SpatiotemporalMemoryBuffer(nn.Module):
    """
    GSBS-Agent 的 System 2 核心几何显式解算与长期记忆缓冲区。
    职责：
    1. 利用反向透视投影将 2D Slot Masks + Depth 提升至 3D 空间。
    2. 计算物体的 3D OBB (带旋转) 并量化为大模型可读的 Geometry Tokens。
    3. 跨帧维护持久化的空间记忆状态，进行时空对齐与噪声滤波。
    """
    def __init__(
        self,
        coord_vocab_size=100,
        spatial_bounds=(-5.0, 5.0),
        sid_match_threshold=2,
        max_match_distance=0.75,
        max_missed_frames=5,
        filter_alpha=0.7,
        mask_threshold=0.5,
        relative_mask_threshold=0.5,
        min_points=10,
        sid_cost_weight=0.35,
        spatial_cost_weight=1.0,
        size_cost_weight=0.25,
        max_sid_distance=None,
    ):
        """
        Args:
            coord_vocab_size (int): 空间坐标量化词表大小
            spatial_bounds (tuple): 物理世界的空间度量边界（单位：米）
        """
        super().__init__()
        self.coord_vocab_size = coord_vocab_size
        self.min_bound, self.max_bound = spatial_bounds
        self.sid_match_threshold = sid_match_threshold
        self.max_match_distance = max_match_distance
        self.max_missed_frames = max_missed_frames
        self.filter_alpha = filter_alpha
        self.mask_threshold = mask_threshold
        self.relative_mask_threshold = relative_mask_threshold
        self.min_points = min_points
        self.sid_cost_weight = float(sid_cost_weight)
        self.spatial_cost_weight = float(spatial_cost_weight)
        self.size_cost_weight = float(size_cost_weight)
        self.max_sid_distance = (
            int(sid_match_threshold) if max_sid_distance is None else int(max_sid_distance)
        )
        
        self.persistent_memory = {}
        self.id_counter = 0
        self.frame_index = 0

    def _normalize_depth_map(self, depth_map):
        if depth_map.dim() == 3:
            return depth_map[:, :, :]
        if depth_map.dim() == 4 and depth_map.shape[1] == 3:
            return depth_map[:, 2, :, :]
        if depth_map.dim() == 4:
            return depth_map[:, 0, :, :]
        raise ValueError(f"Unsupported depth_map shape: {tuple(depth_map.shape)}")

    def _normalize_camera_inputs(self, cam_intrinsics, cam_pose):
        if cam_intrinsics.dim() == 2:
            cam_intrinsics = cam_intrinsics.unsqueeze(0)
        if cam_pose.dim() == 2:
            cam_pose = cam_pose.unsqueeze(0)
        return cam_intrinsics, cam_pose

    def _angle_smooth(self, old_angle, new_angle, alpha):
        old_vec = torch.stack([torch.cos(old_angle), torch.sin(old_angle)], dim=-1)
        new_vec = torch.stack([torch.cos(new_angle), torch.sin(new_angle)], dim=-1)
        mixed = alpha * old_vec + (1 - alpha) * new_vec
        return torch.atan2(mixed[..., 1], mixed[..., 0]).reshape_as(old_angle)

    def _match_score(self, cur_obj, mem_obj):
        """Return a slot-order-independent association cost.

        The source slot index is deliberately not part of this cost.  A
        persistent object is associated using its metric state and SID, so a
        permutation of Slot-Attention outputs cannot rename the object.
        """
        sid_dist = float(torch.sum(cur_obj['sid'] != mem_obj['sid']).item())
        spatial_dist = float(torch.norm(cur_obj['center'] - mem_obj['pos_3d']).item())
        size_scale = max(float(torch.linalg.vector_norm(mem_obj['size_3d']).item()), 1e-3)
        size_dist = float(torch.linalg.vector_norm(cur_obj['size'] - mem_obj['size_3d']).item()) / size_scale
        if sid_dist > self.max_sid_distance or spatial_dist > self.max_match_distance:
            return None
        return (
            self.sid_cost_weight * sid_dist / max(1, cur_obj['sid'].numel())
            + self.spatial_cost_weight * spatial_dist / max(self.max_match_distance, 1e-6)
            + self.size_cost_weight * size_dist
        )

    def _observation_residual(self, cur_obj, mem_obj):
        """Return metric/SID residuals for association auditing."""
        sid_distance = float(torch.sum(cur_obj['sid'] != mem_obj['sid']).item())
        center_distance = float(torch.linalg.vector_norm(cur_obj['center'] - mem_obj['pos_3d']).item())
        size_distance = float(torch.linalg.vector_norm(cur_obj['size'] - mem_obj['size_3d']).item())
        return {
            'sid_edit_distance': sid_distance / max(1, cur_obj['sid'].numel()),
            'world_center_l2': center_distance,
            'size_l2': size_distance,
        }

    def reset(self):
        """Reset episode-local memory without changing model parameters."""
        self.persistent_memory.clear()
        self.id_counter = 0
        self.frame_index = 0

    def _inverse_perspective_projection(self, mask, depth_map, cam_intrinsics, cam_pose):
        """反向透视投影"""
        B, H, W = depth_map.shape
        device = depth_map.device
        
        v, u = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij"
        )
        u = u.unsqueeze(0).repeat(B, 1, 1)
        v = v.unsqueeze(0).repeat(B, 1, 1)
        
        fx, fy = cam_intrinsics[:, 0, 0], cam_intrinsics[:, 1, 1]
        cx, cy = cam_intrinsics[:, 0, 2], cam_intrinsics[:, 1, 2]
        
        z_c = depth_map
        x_c = (u - cx.view(B, 1, 1)) * z_c / fx.view(B, 1, 1)
        y_c = (v - cy.view(B, 1, 1)) * z_c / fy.view(B, 1, 1)
        
        pts_cam = torch.stack([x_c, y_c, z_c, torch.ones_like(z_c)], dim=-1).view(B, H*W, 4)
        pts_world = torch.bmm(pts_cam, cam_pose.transpose(1, 2))
        pts_world = pts_world[:, :, :3]
        
        flat_mask = mask.view(B, H*W)
        # Zero/negative depth is an invalid measurement, not a point at the
        # camera origin.  Accepting it would inject artificial XYZ≈0 points
        # and corrupt the position/size tokens.
        finite_depth = torch.isfinite(depth_map).view(B, H * W)
        positive_depth = (depth_map > 0).view(B, H * W)
        valid_indices = (flat_mask > self.mask_threshold) & finite_depth & positive_depth
        if valid_indices[0].sum() <= self.min_points:
            max_score = flat_mask[0].max()
            if torch.isfinite(max_score) and max_score > 0:
                adaptive_threshold = max_score * self.relative_mask_threshold
                valid_indices = (flat_mask >= adaptive_threshold) & finite_depth & positive_depth
        
        if valid_indices[0].sum() > self.min_points:
            object_points = pts_world[0, valid_indices[0], :]
            object_points = object_points[torch.isfinite(object_points).all(dim=-1)]
            if object_points.shape[0] <= self.min_points:
                return None
            return object_points
        return None

    def _compute_3d_bounding_box(self, points):
        """
        利用主成分分析（PCA）计算 Oriented Bounding Box (OBB)
        返回: center (3), size (3), rotation_z (1) 绕Z轴的角度
        """
        if points is None or points.shape[0] < 3:
            return None, None, None
            
        # 计算中心
        center = points.mean(dim=0)
        
        # 中心化点云 (仅考虑 XY 平面，因为地面物体通常绕Z轴旋转)
        pts_centered = points - center
        pts_xy = pts_centered[:, :2]
        
        # 计算协方差矩阵并做 SVD/PCA
        cov = torch.matmul(pts_xy.T, pts_xy) / (pts_xy.shape[0] - 1)
        # 确保协方差是对称的
        cov = (cov + cov.T) / 2
        
        # 对 2x2 矩阵求特征值和特征向量
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        except RuntimeError:
             # 如果 SVD 失败，退化为 AABB
             min_pts = points.min(dim=0)[0]
             max_pts = points.max(dim=0)[0]
             size = max_pts - min_pts
             return center, size, torch.zeros(1, device=points.device)
            
        # 主方向（特征值最大的对应的特征向量）
        main_dir = eigenvectors[:, 1] # eigh 返回从小到大排序
        angle_z = torch.atan2(main_dir[1], main_dir[0]) # 绕 Z 轴的旋转角 [-pi, pi]
        
        # 将点云投影到局部坐标系以求出紧凑的 Size
        # 构造旋转矩阵
        c, s = torch.cos(angle_z), torch.sin(angle_z)
        R_inv = torch.stack([
            torch.stack([c, s]),
            torch.stack([-s, c])
        ]) # 逆旋转矩阵
        
        pts_local_xy = torch.matmul(pts_xy, R_inv.T)
        
        # Z 轴不旋转，直接取极值
        z_min = pts_centered[:, 2].min()
        z_max = pts_centered[:, 2].max()
        
        xy_min = pts_local_xy.min(dim=0)[0]
        xy_max = pts_local_xy.max(dim=0)[0]
        
        size_x = xy_max[0] - xy_min[0]
        size_y = xy_max[1] - xy_min[1]
        size_z = z_max - z_min
        
        size = torch.stack([size_x, size_y, size_z])
        
        # 返回角度包装为 Tensor
        angle_z_tensor = angle_z.reshape(1)
        
        return center, size, angle_z_tensor

    def _quantize_to_tokens(self, value, is_angle=False):
        """
        量化连续度量。支持坐标/尺寸（依据 spatial_bounds）和角度（-pi 到 pi）
        """
        if is_angle:
            min_b, max_b = -np.pi, np.pi
        else:
            min_b, max_b = self.min_bound, self.max_bound
            
        clamped = torch.clamp(value, min_b, max_b)
        normalized = (clamped - min_b) / (max_b - min_b)
        token_ids = (normalized * (self.coord_vocab_size - 1)).long()
        return token_ids

    def update_buffer_and_extract_tokens(self, sid_tokens, recon_masks, depth_map, cam_intrinsics, cam_pose):
        """更新记忆并提取 Token 流"""
        B, num_slots, _, H, W = recon_masks.shape
        if B != 1:
            raise ValueError("SpatiotemporalMemoryBuffer currently supports batch size 1")
        current_frame_objects = []
        z_depth_all = self._normalize_depth_map(depth_map)
        cam_intrinsics, cam_pose = self._normalize_camera_inputs(cam_intrinsics, cam_pose)

        # 单帧解算
        for s in range(num_slots):
            single_mask = recon_masks[0, s, 0, :, :]
            single_sid = sid_tokens[0, s, :]
            z_depth = z_depth_all[0:1, :, :]
                
            pts_3d = self._inverse_perspective_projection(single_mask, z_depth, cam_intrinsics, cam_pose)
            
            # 使用带 PCA 旋转的 OBB 解算
            center, size, angle_z = self._compute_3d_bounding_box(pts_3d)
            
            if center is not None:
                current_frame_objects.append({
                    'sid': single_sid,
                    'center': center,
                    'size': size,
                    'angle_z': angle_z,
                    'source_slot': s,
                })

        # 跨帧滤波。先建立全部候选边，再按全局最低代价分配；这样
        # 当前 slot 的排列顺序不会决定 persistent object id。
        matched_keys = set()
        candidate_edges = []
        for cur_idx, cur_obj in enumerate(current_frame_objects):
            for mem_key, mem_obj in self.persistent_memory.items():
                score = self._match_score(cur_obj, mem_obj)
                if score is not None:
                    candidate_edges.append((score, cur_idx, mem_key))
        candidate_edges.sort(key=lambda edge: edge[0])
        assignments = {}
        for score, cur_idx, mem_key in candidate_edges:
            if cur_idx in assignments or mem_key in matched_keys:
                continue
            assignments[cur_idx] = (mem_key, score)
            matched_keys.add(mem_key)

        for cur_idx, cur_obj in enumerate(current_frame_objects):
            assignment = assignments.get(cur_idx)
            matched_key = assignment[0] if assignment is not None else None
            best_score = assignment[1] if assignment is not None else None
            
            if matched_key is not None:
                mem = self.persistent_memory[matched_key]
                residual = self._observation_residual(cur_obj, mem)
                alpha_filter = self.filter_alpha
                mem['pos_3d'] = alpha_filter * mem['pos_3d'] + (1 - alpha_filter) * cur_obj['center']
                mem['size_3d'] = alpha_filter * mem['size_3d'] + (1 - alpha_filter) * cur_obj['size']
                mem['angle_z'] = self._angle_smooth(mem['angle_z'], cur_obj['angle_z'], alpha_filter)
                mem['sid'] = cur_obj['sid']
                mem['history_count'] += 1
                mem['missed_count'] = 0
                mem['last_seen_step'] = self.frame_index
                mem['confidence'] = min(1.0, float(mem.get('confidence', 0.5)) + 0.1)
                mem['status'] = 'active'
                mem['lifecycle'] = 'confirmed' if mem['history_count'] >= 2 else 'candidate'
                mem['last_association_cost'] = float(best_score)
                mem['last_observation_residual'] = residual
                mem['sid_stability'] = float(
                    1.0 - residual['sid_edit_distance']
                )
                mem['world_geometry_stability'] = float(
                    1.0 / (1.0 + residual['world_center_l2'])
                )
                # Audit only; never use source_slot for future association.
                mem['last_source_slot'] = int(cur_obj.get('source_slot', -1))
            else:
                new_key = f"obj_{self.id_counter}"
                self.persistent_memory[new_key] = {
                    'sid': cur_obj['sid'],
                    'pos_3d': cur_obj['center'],
                    'size_3d': cur_obj['size'],
                    'angle_z': cur_obj['angle_z'],
                    'history_count': 1,
                    'missed_count': 0,
                    'first_seen_step': self.frame_index,
                    'last_seen_step': self.frame_index,
                    'confidence': 0.6,
                    'status': 'active',
                    'lifecycle': 'candidate',
                    'last_association_cost': None,
                    'last_source_slot': int(cur_obj.get('source_slot', -1)),
                    'last_observation_residual': None,
                    'sid_stability': 1.0,
                    'world_geometry_stability': 1.0,
                }
                matched_keys.add(new_key)
                self.id_counter += 1

        for mem_key in list(self.persistent_memory.keys()):
            if mem_key in matched_keys:
                continue
            mem = self.persistent_memory[mem_key]
            mem['missed_count'] = int(mem.get('missed_count', 0)) + 1
            mem['confidence'] = max(0.0, float(mem.get('confidence', 0.5)) - 0.15)
            mem['status'] = 'occluded' if mem['missed_count'] <= self.max_missed_frames else 'stale'

        stale_keys = [
            key for key, value in self.persistent_memory.items()
            if value.get('missed_count', 0) > self.max_missed_frames
        ]
        for key in stale_keys:
            del self.persistent_memory[key]
        self.frame_index += 1

        # 序列化组装
        memory_tokens_stream = []
        
        for obj_id, obj_data in self.persistent_memory.items():
            sid_str = " ".join([f"sid_{t.item()}" for t in obj_data['sid']])
            
            pos_tokens = self._quantize_to_tokens(obj_data['pos_3d'])
            size_tokens = self._quantize_to_tokens(obj_data['size_3d'])
            angle_token = self._quantize_to_tokens(obj_data['angle_z'], is_angle=True)
            
            pos_str = f"x_{pos_tokens[0]} y_{pos_tokens[1]} z_{pos_tokens[2]}"
            size_str = f"sx_{size_tokens[0]} sy_{size_tokens[1]} sz_{size_tokens[2]}"
            angle_str = f"rot_z_{angle_token[0]}"
            status_str = obj_data.get('status', 'active')
            lifecycle_str = obj_data.get('lifecycle', 'candidate')
            conf_token = int(round(float(obj_data.get('confidence', 0.0)) * (self.coord_vocab_size - 1)))
            sid_stability = int(round(float(obj_data.get('sid_stability', 0.0)) * (self.coord_vocab_size - 1)))
            geometry_stability = int(round(float(obj_data.get('world_geometry_stability', 0.0)) * (self.coord_vocab_size - 1)))
            
            # 加入了 rot 字段
            obj_protocol = (
                f"<obj id='{obj_id}' status='{status_str}' lifecycle='{lifecycle_str}' conf='c_{conf_token}' sid_stability='ss_{sid_stability}' geometry_stability='gs_{geometry_stability}'> "
                f"<sid> {sid_str} </sid> <pos> {pos_str} </pos> "
                f"<size> {size_str} </size> <rot> {angle_str} </rot> </obj>"
            )
            memory_tokens_stream.append(obj_protocol)
            
        return "\n".join(memory_tokens_stream)
