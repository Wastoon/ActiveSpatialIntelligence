# data_pipeline/pack_dataset.py
import os
import sys
import argparse
import h5py
import numpy as np
import torch
import cv2  # 用于高效解码原始视频帧

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_pipeline.pi3_wrapper import Pi3GeometryExtractor
from data_pipeline.siglip2_wrapper import SigLIP2FeatureExtractor

def load_raw_video_to_tensor(video_path, target_size=(64, 64)):
    """
    数据处理底层工具：利用 OpenCV 将任意原始 mp4 视频流解码为 PyTorch Tensor
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        # OpenCV 默认是 BGR，需转换为 RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # 统一缩放到模型处理的分辨率宽高
        frame = cv2.resize(frame, target_size)
        frames.append(frame)
        
    cap.release()
    
    # 转换为 [T, C, H, W] 形状的张量，并在 0-1 之间归一化
    video_np = np.stack(frames, axis=0) # [T, H, W, 3]
    video_tensor = torch.from_numpy(video_np).permute(0, 3, 1, 2).float() / 255.0
    return video_tensor

def pack_raw_assets_to_hdf5(video_dir, output_h5_path, device="cuda"):
    """
    核心处理方法：扫描原始视频，调用 π³ 与 SigLIP 离线蒸馏，总装打包为统一的 HDF5 空间特征库。
    """
    print(f"🎬 启动 GSBS-Agent 数据流水线：正在扫描原始视频目录 【{video_dir}】...")
    video_files = [f for f in os.listdir(video_dir) if f.endswith(('.mp4', '.avi', '.mkv'))]
    
    if not video_files:
        print(f"❌ 错误：在 {video_dir} 中未发现任何有效的原始视频文件！")
        return

    pi3 = Pi3GeometryExtractor(device=device)
    siglip = SigLIP2FeatureExtractor(device=device)

    # Create one HDF5 file per video, matching EmbodiedSpatialDataset's root-level schema.
    output_is_dir = output_h5_path.endswith(os.sep) or os.path.isdir(output_h5_path) or len(video_files) > 1
    if output_is_dir:
        os.makedirs(output_h5_path, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(output_h5_path) or ".", exist_ok=True)

    for idx, v_file in enumerate(video_files):
        episode_id = f"episode_{idx:04d}"
        video_path = os.path.join(video_dir, v_file)
        h5_path = (
            os.path.join(output_h5_path, f"{episode_id}.h5")
            if output_is_dir else output_h5_path
        )
        print(f"\n[序列 {idx+1}/{len(video_files)}] 正在处理视频 ──> {v_file}")

        try:
            video_tensor = load_raw_video_to_tensor(video_path, target_size=(224, 224))
            T, C, H, W = video_tensor.shape
            print(f"   - 视频解码成功，共计 【{T}】 帧时空流。")
        except Exception as e:
            print(f"   - ❌ 视频解码失败，跳过该 Episode。错误原因: {e}")
            continue

        video_batch = video_tensor.unsqueeze(0).to(device)

        print("   - ⏳ 正在调用 Pi3/Pi3X 模型解算几何伪真值...")
        with torch.no_grad():
            depth, normal, pose, point_cloud, _world_point_cloud, intrinsics = pi3.extract_geometry(video_batch)

            print("   - ⏳ 正在调用 SigLIP 模型提取区域语义特征图...")
            siglip_features = siglip.extract_dense_features(video_batch.squeeze(0))

        # If a source dataset provides GT poses, prefer dataset-specific processors.
        ego_motion_matrices = pose.squeeze(0).cpu().numpy()

        with h5py.File(h5_path, 'w') as h5_file:
            h5_file.attrs["episode_id"] = episode_id
            h5_file.attrs["source_video"] = os.path.abspath(video_path)
            h5_file.attrs["schema_version"] = "gsbs_v1_root_frames"

            frames_group = h5_file.create_group("frames")
            frames_group.create_dataset('rgb', data=video_tensor.cpu().numpy(), compression="gzip")
            frames_group.create_dataset('depth', data=depth.squeeze(0).cpu().numpy(), compression="gzip")
            frames_group.create_dataset('normal', data=normal.squeeze(0).cpu().numpy(), compression="gzip")
            frames_group.create_dataset('point_cloud', data=point_cloud.squeeze(0).cpu().numpy(), compression="gzip")
            h5_file.create_dataset('siglip_features', data=siglip_features.cpu().numpy(), compression="gzip")
            h5_file.create_dataset('ego_motion', data=ego_motion_matrices, compression="gzip")
            h5_file.create_dataset('cam_intrinsics', data=intrinsics.squeeze(0).cpu().numpy(), compression="gzip")

        print(f"   - ✅ {episode_id} 已写入统一 HDF5 Schema: {h5_path}")
            
    print(f"\n数据打包完成，最终产物: {output_h5_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GSBS-Agent Data Pipeline: Raw Video to Multimodal HDF5 Packer")
    parser.add_argument("--video_dir", type=str, required=True, help="原始原始录制视频文件目录 (.mp4)")
    parser.add_argument("--output_h5", type=str, required=True, help="输出的最终打包 .h5 路径")
    parser.add_argument("--device", type=str, default="cuda", help="运行专家模型推理的硬件设备")
    
    args = parser.parse_args()
    pack_raw_assets_to_hdf5(args.video_dir, args.output_h5, args.device)
