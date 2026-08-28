import os
import sys
import torch
import torch.nn as nn
import numpy as np

# 将 Pi3 源码加入系统路径
PI3_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "Pi3")
if PI3_ROOT not in sys.path:
    sys.path.append(PI3_ROOT)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PI3_WEIGHTS = os.path.join(REPO_ROOT, "weights", "pi3", "model.safetensors")

from pi3.models.pi3x import Pi3X
from pi3.utils.geometry import depth_normal_edge, recover_intrinsic_from_rays_d

class Pi3GeometryExtractor(nn.Module):
    """
    Pi3 (Scalable Permutation-Equivariant Visual Geometry Learning) 提取器。
    从视频流解算尺度一致的伪真值深度图 (Depth)、表面法向 (Normal) 与相机位姿 (Pose)。
    """
    def __init__(self, weights_path=None, device="cuda", allow_uninitialized=False):
        super().__init__()
        self.device = device
        weights_path = weights_path or DEFAULT_PI3_WEIGHTS
        print(f"Initializing Pi3X Geometry Extractor on {device}...")
        
        self.model = Pi3X().to(device).eval()
        
        if weights_path and os.path.exists(weights_path):
            print(f"Loading Pi3X weights from {weights_path}")
            from safetensors.torch import load_file
            weight = load_file(weights_path)
            self.model.load_state_dict(weight, strict=False)
        else:
            message = (
                f"Pi3 weights not found at {weights_path}. Download or place the Pi3/Pi3X "
                "weights there, or pass allow_uninitialized=True only for local smoke tests."
            )
            if not allow_uninitialized:
                raise FileNotFoundError(message)
            print(f"WARNING: {message}")
            
    @torch.no_grad()
    def extract_geometry(self, video_frames, max_frames=1):
        """
        Args:
            video_frames: [B, T, C, H, W] 视频流张量，需在 0~1 之间
            max_frames: 超过该帧数时自动分块处理以防 OOM
        Returns:
            depth: [B, T, 1, H, W] (float32)
            normal: [B, T, 3, H, W] (float32)
            pose: [B, T, 4, 4] (float32)
            point_cloud: [B, T, 3, H, W] (float32) 局部坐标系下的点云
            world_point_cloud: [B, T, 3, H, W] (float32) 世界坐标系下的点云
            intrinsics: [B, T, 3, 3] (float32) 相机内参
        """
        B, T, C, H, W = video_frames.shape
        # print(f'max_frames={max_frames}, video_frames.shape={video_frames.shape}')
        
        # 分块处理逻辑：为了防止 CPU 内存不足或 GPU OOM，如果 T 过大则拆分
        if T > max_frames:
            depth_list, normal_list, pose_list, pc_list, pc_w_list, intrinsics_list = [], [], [], [], [], []
            for i in range(0, T, max_frames):
                chunk = video_frames[:, i:i+max_frames]
                d, n, p, pc, pc_w, intr = self.extract_geometry(chunk, max_frames=max_frames)
                depth_list.append(d)
                normal_list.append(n)
                pose_list.append(p)
                pc_list.append(pc)
                pc_w_list.append(pc_w)
                intrinsics_list.append(intr)
            
            return (
                torch.cat(depth_list, dim=1),
                torch.cat(normal_list, dim=1),
                torch.cat(pose_list, dim=1),
                torch.cat(pc_list, dim=1),
                torch.cat(pc_w_list, dim=1),
                torch.cat(intrinsics_list, dim=1)
            )
        
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        
        if self.device == "cpu":
            # CPU autocast only supports bfloat16 or float16 in PyTorch, not float32.
            # If device is CPU, we can just run it without autocast or use bfloat16.
            # Here we skip autocast entirely for CPU to avoid the warning and potential crash.
            res = self.model(video_frames)
        else:
            with torch.amp.autocast(self.device, dtype=dtype):
                print(f"video_frames.shape={video_frames.shape}, dtype={video_frames.dtype}, device={video_frames.device}")
                res = self.model(video_frames)
            
        # Pi3 返回的 res 中包含：
        # local_points: 局部坐标系下的点云 [B, T, H, W, 3]
        # camera_poses: 估计的相机位姿 [B, T, 4, 4] (SE3)
        # points: 世界坐标系下的点云 [B, T, H, W, 3]
        # conf: 置信度
        
        local_points = res['local_points'] # [B, T, H, W, 3]
        world_points = res['points'] # [B, T, H, W, 3]
        
        # 深度图就是 local_points 的 Z 坐标
        depth = local_points[..., 2:3] # [B, T, H, W, 1]
        depth = depth.permute(0, 1, 4, 2, 3).to(torch.float32) # [B, T, 1, H, W] 转为 float32 避免保存出错
        
        # 提取置信度 mask 并滤除边缘点 (根据 Pi3X example)
        # res['conf']: [B, T, H, W, 1]
        masks = torch.sigmoid(res['conf'][..., 0]) > 0.1
        non_edge = ~depth_normal_edge(local_points, rtol=0.03, mask=masks)
        masks = torch.logical_and(masks, non_edge) # [B, T, H, W]

        # write_ply(res['points'][0][masks[0]].cpu(), video_frames[0].permute(0, 2, 3, 1)[masks[0]],'debug.ply')
        
        # 将无效深度置零 (或者您需要的其它处理)
        masks_expanded = masks.unsqueeze(2) # [B, T, 1, H, W]
        depth = depth * masks_expanded.to(torch.float32)
        
        # 法向图：利用 local_points 估算
        from pi3.utils.geometry import points_to_normals
        normal, _ = points_to_normals(local_points) # [B, T, H, W, 3]
        normal = normal.permute(0, 1, 4, 2, 3).to(torch.float32) # [B, T, 3, H, W] 转为 float32
            
        # 相机位姿
        if 'camera_poses' in res:
            pose = res['camera_poses'].to(torch.float32) # [B, T, 4, 4]
        else:
            pose = torch.eye(4, device=self.device).unsqueeze(0).unsqueeze(0).repeat(B, T, 1, 1).to(torch.float32)
            
        # 提取内参
        rays_d = torch.nn.functional.normalize(local_points, dim=-1)
        intrinsics = recover_intrinsic_from_rays_d(rays_d, force_center_principal_point=True).to(torch.float32) # [B, T, 3, 3]
            
        # 将深度图/局部坐标点云输出保存
        # 将无置信度的无效点云置为 NaN 以便后续过滤
        masks_pc = masks.unsqueeze(-1) # [B, T, H, W, 1]
        local_points = torch.where(masks_pc, local_points, torch.tensor(float('nan'), device=local_points.device, dtype=local_points.dtype))
        point_cloud = local_points.permute(0, 1, 4, 2, 3).to(torch.float32) # [B, T, 3, H, W]
        
        # world_points = torch.where(masks_pc, world_points, torch.tensor(float('nan'), device=world_points.device, dtype=world_points.dtype))
        world_point_cloud = world_points.permute(0, 1, 4, 2, 3).to(torch.float32) # [B, T, 3, H, W]
            
        return depth, normal, pose, point_cloud, world_point_cloud, intrinsics
