# 基于自学习具身标记化的度量校准主动空间记忆系统
# (Metric-Calibrated Active Spatial Memory via Self-Learned Embodied Tokenization)

<div align="center">

[![License: BSD-3-Clause](https://shields.io)](LICENSE)
[![Python 3.10+](https://shields.io)](https://python.org)
[![PyTorch 2.0+](https://shields.io)](https://pytorch.org)
[![Status: Research Prototype](https://shields.io)](STATUS.md)

**一种面向长效 3D 场景维护与主动推理（Active Inference）的 AI 原生具身信念状态系统**

[📄 Position Paper (ArXiv)]() | [🌐 项目主页]() | [📊 评测数据集]()

</div>

---

## 💡 核心研究动机 (Motivation)

当前最先进的多模态大模型（VLM）主要通过静态、一次性的视觉问答（VQA）基准（如 *R3D, SpatialCLI, VideoThinker*）来处理空间智能。虽然这些模型在特定的静态帧上取得了高分，但在充满连续、动态变化和重度遮挡的真实物理交互中，它们仍暴露出三个关键缺口：

1. **缺乏持久化信念状态（Persistent Belief State）：** 物理空间是连续演进的，物体会被移动、隐藏或离开视野。现有的方法盲目地逐帧重复调用繁重的 VLM 骨干网络或外部视觉专家 API，不仅导致计算算力崩溃，更无法维护时空维度上的物体实例一致性。
2. **直觉语义与物理度量的割裂（Metric-Semantic Divide）：** 纯自回归大模型（LLM）擅长处理粗粒度的定性关系（如“在左边”、“靠近”），但难以稳定输出可审计的高精度物理度量（如确切的 3D 坐标、三维边界框体积和旋转朝向），而这对于机器人操作（Manipulation）和 AR 导航至关重要。
3. **被动接收特征 vs. 主动推理（Active Inference）：** 现有的做题家模型只能被动接收输入图像。一个真正具备物理世界常识的空间智能体，必须能够**“知道自己不知道”**（即定量评估自身对空间信念的不确定性），并通过可评估的策略动作（如走近看、绕到障碍物后面看）主动降低空间信念的不确定性。

### 我们的解法：生成式空间信念状态 (GSBS)
本框架（**ActiveSpatialIntelligence**）探索一条不同于传统视频帧堆叠的感知路径。我们避免将高维冗余的视频像素或重度连续高斯协方差直接作为大模型的长上下文，而是将连续时空流压缩为对象级、可编辑的离散符号流。

通过为每个发现的实体实例分配一个 4-8 位 Token 长度的 **物理语义 ID（SID）**，并结合 **量化几何度量 Token**，本项目的目标是将对象级 3D 世界状态压缩到小规模结构化上下文中；具体 Token 预算和精度需要在 ADT/Ego4D/OXE 或仿真环境中正式评估。

空间和语义的不确定性在本原型中被建模为离散空间 Token 与动作分布上的 **信息熵/困惑度（Perplexity）**。当前代码已包含 Stage 1/Stage 2 的最小训练骨架，但主动感知策略、高精度几何误差和长时序稳定性仍需要通过 `STATUS.md` 中列出的正式评估闭环验证。

---

## 🏗️ 系统架构设计与四大核心模块

```text
连续第一视角 / 机器人摄像头视频流输入 (T, C, H, W)
  -> 模块 1：实例分割与语义锚定
     - Slot-Attention 候选实例发现
     - 局部 Slot 特征与 SigLIP 文本空间对齐
  -> 模块 2：残差向量量化引擎
     - 多层 RVQ 码本逐层拟合空间特征残差
     - 输出 4-8 位离散 SID 码流候选
  -> 模块 3：时空记忆缓冲区
     - 基于深度、位姿和相机内参反投影点云
     - 估计 3D 包围盒并用 SID + 空间距离做跨帧匹配和平滑更新
  -> 模块 4：生成式空间推理器
     - 读取结构化记忆串和任务提示
     - 原型阶段以动作分布熵和 reward 近似研究主动感知策略
```

---

## 🛠️ 仓库文件层级架构说明 (Repository Tree)

```text
ActiveSpatialIntelligence/
├── configs/
│   ├── stage1_pretrain.yaml      # 第一阶段：Slot-RVQ-VAE 预训练重构与损失矩阵均衡配置
│   └── stage2_ppo_agent.yaml     # 第二阶段：大模型大脑 PPO 原型配置
├── data_pipeline/
│   ├── dataset.py                # 线程安全、多进程延迟加载（Lazy）的 HDF5 密集数据加载器
│   ├── pack_dataset.py           # 总装流水线：将原始 mp4 视频离线多模态蒸馏并打包为 .h5
│   ├── pi3_wrapper.py            # 几何特征离线提取：调用 Pi3/Pi3X 生成深度、法向和位姿
│   └── siglip2_wrapper.py        # 语义特征离线提取：调用 SigLIP 抽取区域语义特征
├── losses/
│   └── spatial_losses.py         # 五维联合损失函数矩阵 (RGB + 几几何 + Normal + SigLIP + RVQ)
├── models/
│   ├── slot_attention.py         # 自监督物体发现插槽竞争模块
│   ├── rvq_engine.py             # 残差向量量子化综合前端感知底座类
│   ├── spatial_decoder.py        # 空间广播混合重构解码器
│   ├── memory_buffer.py          # System 2 显式投影、AABB解算、跨帧匹配与平滑更新
│   └── agent_brain.py            # System 1 Actor-Critic 大语言模型大脑（共享骨干特征通路）
├── scripts/
│   ├── run_stage1_pretrain.py    # 第一阶段自监督筑基循环控制前向/反向主脚本
│   └── run_stage2_rl_fine_tune.py# 第二阶段 Actor-Critic/PPO 原型脚本
└── tests/                        # 基础单元测试，覆盖数据读取、核心张量契约和梯度 smoke
```

---

## 🚀 快速启动指南 (Quick Start)

### 1. 依赖安装与物理环境配置
克隆仓库并安装核心算法依赖。当前代码路径以 PyTorch 原型为主；`verl` 集成尚未完成。

```bash
git clone https://github.com
cd ActiveSpatialIntelligence
pip install -r requirements.txt
```

### 2. 零硬件门槛数据总装流水线 (特征蒸馏)
在没有真实物理机械臂或大型仿真环境（如 Isaac Lab）的早期阶段，可以先使用第一视角或机器人录制视频（如 *Aria Digital Twin, Ego4D, 或 Open X-Embodiment* 的 `.mp4`）验证离线数据流。

运行总装脚本，系统将调用离线 [π³ 几何网络](1.1.1) 与 SigLIP 特征提取器，生成统一标准化的 HDF5 特征库：

```bash
python data_pipeline/pack_dataset.py \
    --video_dir data/raw_videos \
    --output_h5 data/processed_h5/ \
    --device cuda
```

### 3. 第一阶段：前端感知网络自监督筑基预训练
启动主循环，训练 Slot-RVQ-VAE 引擎学习实例级 Slot 表征，并将其压缩为 4-8 位离散 SID Token 串。训练指标和可视化掩码可在 Wandb 面板上实时监控；SID 稳定性需要通过时序编辑距离等指标单独验证。

```bash
python scripts/run_stage1_pretrain.py \
    --h5_train_path data/aria_digital_twin_train.h5
```

当前仓库已经生成的 ADT demo 样例可以先这样跑通训练和验证日志：

```bash
python scripts/run_stage1_pretrain.py \
    --h5_train_path assets/h5_data/adt_demo \
    --save_dir checkpoints/stage1_adt_demo \
    --num_slots 4 \
    --slot_dim 64 \
    --sid_length 4 \
    --codebook_size 128 \
    --img_size 64 \
    --batch_size 1 \
    --epochs 1 \
    --index_all_frames \
    --val_split 0.5 \
    --wandb_project ActiveSpatialIntelligence_V1 \
    --wandb_run_name stage1_adt_demo \
    --wandb_mode online \
    --require_wandb \
    --log_interval 1 \
    --vis_interval 1 \
    --log_media_samples 1
```

正式训练建议显式打开 W&B，并提供独立验证集。注意：下面的 `assets/h5_data/adt_train` 和 `assets/h5_data/adt_val` 是正式数据目录占位名，需要先由 `data_pipeline/process_adt.py` 生成。脚本会记录每个 batch/epoch 的 `total_loss`、`loss_rgb`、`loss_geometry`、`loss_geometry_depth`、`loss_geometry_normal`、`loss_siglip`、`commitment_loss`，以及 `rgb_mae`、`depth_mae`、`normal_cosine`、`mask_entropy`、`sid_code_usage_fraction` 等验证指标；同时定期上传输入与重建的 RGB/depth/normal、SigLIP feature norm 和 slot assignment：

```bash
python scripts/run_stage1_pretrain.py \
    --h5_train_path assets/h5_data/adt_train \
    --h5_val_path assets/h5_data/adt_val \
    --save_dir checkpoints/stage1_adt \
    --wandb_project ActiveSpatialIntelligence_V1 \
    --wandb_run_name stage1_adt_slot_rvq \
    --wandb_mode online \
    --require_wandb \
    --log_interval 10 \
    --vis_interval 100 \
    --val_interval 1 \
    --log_media_samples 2
```

如果只做本地 smoke test，可以使用 `--wandb_mode disabled`；但正式实验建议保留 `--require_wandb`，避免 W&B 缺失时静默漏记关键实验日志。

可选地使用连续窗口做早期时序实验：

```bash
python scripts/run_stage1_pretrain.py \
    --h5_train_path data/processed_h5 \
    --sequence_length 2 \
    --frame_stride 1
```

默认情况下每个 episode 只取一个起始窗口；只有显式加入 `--index_all_frames` 才会展开所有滑动窗口。

### 4. 第二阶段：大模型大脑 PPO 主动感知微调
冻结第一阶段训练好的前端。启动 Stage 2 原型循环，通过 Actor-Critic 架构研究动作策略与空间记忆之间的接口。当前脚本还不是完整 `verl` PPO 闭环；主动感知收益必须用真实 checkpoint、环境日志和任务成功率验证：

```bash
python scripts/run_stage2_rl_fine_tune.py \
    --config configs/stage2_ppo_agent.yaml \
    --h5_env_path data/aria_digital_twin_train.h5
```

缺少 Stage 1 checkpoint 时脚本会直接失败；`--allow_random_frontend` 只允许用于开发烟测，不能用于实验结论。

### 5. 自动化测试套件运行
在向远程 GitHub 仓库推送生产更新或消融代码前，运行 `pytest` 自动化校验反向透视矩阵、李群矩阵约束以及梯度流。

```bash
pytest tests/
```

---

## 📊 预期的消融实验与 SOTA 范式对比

| 评估核心指标维度 | 传统端到端多模态大模型 | 外挂工具智能体 (R3D / SpatialCLI) | 统一的 GSBS-Agent (本工作) |
| :--- | :--- | :--- | :--- |
| **上下文窗口开销 (Context)** | 随视频帧数线性增长 ($O(T)$) | 较高 (频繁的工具调用与文本序列化) | 目标：对象级状态小规模结构化上下文 |
| **3D 目标定位绝对误差 (MAE)**| $> 35\text{ cm}$ (极易发生幻觉与尺度漂移) | $\sim 8\text{ cm}$ (高度依赖单帧图像的选取) | 待 ADT 评估验证 |
| **长时序抗重度遮挡韧性** | 易丢失目标实体索引 | 较差 (无法增量维护和更新场景过期图谱) | 待 SID 时序稳定性评估验证 |
| **空间感知行动策略** | 纯被动、僵化、只能机械作答 | 被动。依赖外部专家 API 的调度 | 待环境闭环验证：基于不确定性的视角选择 |

---

> 当前表格是研究目标和预期评估维度，不是本仓库已经验证完成的实验结果。实现状态、占位逻辑和合规限制见 [STATUS.md](STATUS.md)。

## 🤝 学术引用与研究贡献

如果您在具身智能、主动推理、大模型原生符号化标记或世界模型等前沿学术领域的研究中用到了本框架或代码资产，请按照以下规范引用我们的立场工作：

```bibtex
@article{wastoon2026metric,
  title={Metric-Calibrated Active Spatial Memory via Self-Learned Embodied Tokenization},
  author={Wastoon, AI-Collaborator},
  journal={arXiv preprint arXiv:2026.xxxx},
  year={2026}
}
```
