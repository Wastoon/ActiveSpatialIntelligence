# GSBS-Agent Data Pipeline

## 1. 黄金资产库原始数据下载指南

由于版权、数据安全和存储规模的限制，原始数据集需要您使用官方工具并签署相应协议后下载。

### Aria Digital Twin (ADT)
- **协议与下载**: 请访问 [Project Aria 官网](https://about.meta.com/realitylabs/projectaria/datasets/) 申请下载权限。
- **使用工具**: 使用 `projectaria_tools` (Python API) 或 AWS CLI 进行下载。
- **推荐序列**: ADT 提供极为精准的 3D bounding boxes 和眼动追踪。下载后需提取 RGB 帧和 GT Poses。

### Ego4D
- **协议与下载**: 请访问 [Ego4D 官网](https://ego4d-data.org/) 签署 EULA 并获取 CLI credentials。
- **下载命令示例**:
  ```bash
  ego4d --output_directory ~/ego4d_data --datasets full_scale
  ```

### Open X-Embodiment (OXE)
- **下载**: OXE 数据集托管在 Google Cloud Storage 和 HuggingFace 上。数据量极大（多达数 TB），格式通常为 TFDS/RLDS。
- **参考**: [Open X-Embodiment GitHub](https://github.com/google-deepmind/open_x_embodiment)

## 2. 数据处理流执行

我们将使用 `Pi3` 提取几何深度、法向和位姿，并使用 `SigLIP2` 提取区域语义特征，最终打包为统一的 HDF5 字典 Schema 供训练使用。

当前工程入口遵循以下约束：

- `Pi3GeometryExtractor` 默认要求 `weights/pi3/model.safetensors` 存在。权重缺失会直接失败，避免未初始化几何模型污染实验结果。
- `process_adt.py` 已接入 ADT 序列目录中的 `metadata.json`, `instances.json`, `aria_trajectory.csv`, `scene_objects.csv`, `2d_bounding_box.csv`, `3d_bounding_box.csv` 和 VRS/导出图像帧。没有导出 RGB 帧时，需要安装 `projectaria_tools` 读取 `video.vrs`；不会自动生成 dummy 帧。
- `process_ego4d.py` 还不是正式数据加载器；默认拒绝运行。只有本地烟测可显式加 `--allow_dummy_data`，这些输出不能用于论文指标。
- OXE 和通用视频打包入口是当前可执行的数据处理路径，但 Pi3/Pi3X 权重上游声明为 CC BY-NC 4.0，商业落地前必须替换或重新授权。
- OXE 转换器会为不同 RLDS 子集自动选择 RGB、action、language、reward、terminal 字段，并把所选字段写入 HDF5 attrs。`robot_action` 保留原始连续动作维度和 `action_schema`，不假定所有机器人共享同一底层动作语义。这个数据源主要用于 Stage 2 离线策略/行为克隆预热；Stage 1 表征训练和厘米级几何评估应优先接入 ADT 的真值轨迹、深度、2D/3D bbox、实例和分割资产。
- 统一 HDF5 schema 为 root-level episode: `frames/rgb`, `frames/depth`, `frames/normal`, `frames/point_cloud`, `siglip_features`, `ego_motion`, optional `cam_intrinsics`, optional `robot_action`, optional `robot_state`, optional `reward`, optional `discount`, optional `is_first`, optional `is_last`, optional `is_terminal`, optional `language_instruction`, optional `language_embedding`, optional `gt_instances_evaluation_only`。

```bash
# 1. 通用视频特征蒸馏
python data_pipeline/pack_dataset.py \
  --video_dir data/raw_videos \
  --output_h5 data/processed_h5 \
  --device cuda

# 2. OXE TFRecord 预处理
python data_pipeline/process_oxe.py \
  --raw_dir /path/to/oxe/bridge/0.1.0 \
  --out_dir assets/h5_data \
  --split train

# 先审计某个 OXE 子集的真实 schema，不加载 Pi3/SigLIP
python data_pipeline/process_oxe.py \
  --raw_dir /mnt/LF_rongye_lbs/datasetOEX/bridge/0.1.0 \
  --dry_run_schema \
  --max_tfrecord_files 1

# 3. 批处理多个 OXE 数据集
python data_pipeline/batch_process_oxe.py \
  --base_dir /path/to/oxe_root \
  --out_base_dir assets/h5_data \
  --split train \
  --skip_existing

# 对本地 OEX 下载目录做小规模 schema 巡检
python data_pipeline/batch_process_oxe.py \
  --base_dir /mnt/LF_rongye_lbs/datasetOEX \
  --specific_datasets bridge asu_table_top_converted_externally_to_rlds language_table \
  --dry_run_schema \
  --max_tfrecord_files 1 \
  --max_episodes_per_dataset 1

# 4. ADT schema 巡检：不加载 Pi3/SigLIP，不解码 VRS
python data_pipeline/process_adt.py \
  --raw_dir /mnt/LF_rongye_lbs/adt/projectaria_tools_adt_data \
  --out_dir /tmp/adt_h5 \
  --dry_run_schema \
  --max_sequences 1

# 5. ADT 正式转换：需要 projectaria_tools 能读取 video.vrs，
#    或者序列目录下已有 rgb/images/frames 等导出帧目录
python data_pipeline/process_adt.py \
  --raw_dir /mnt/LF_rongye_lbs/adt/projectaria_tools_adt_data \
  --out_dir assets/h5_data/adt \
  --max_sequences 1 \
  --max_frames 128 \
  --prefer_adt_depth \
  --adt_depth_unit auto
```
