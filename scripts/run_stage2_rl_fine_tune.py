import os
import sys
import argparse
import json
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
try:
    import wandb
except ImportError:
    wandb = None

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# 导入核心系统组件
from models.rvq_engine import ResidualQuantizerEngine
from models.memory_buffer import SpatiotemporalMemoryBuffer
from data_pipeline.dataset import EmbodiedSpatialDataset

def parse_args():
    parser = argparse.ArgumentParser(description="GSBS-Agent Stage 2: Generative Brain PPO Fine-tuning Loop")
    parser.add_argument("--config", type=str, default="configs/stage2_ppo_agent.yaml", help="PPO 强化学习配置文件路径")
    parser.add_argument("--h5_env_path", type=str, required=True, help="充当交互环境的 HDF5 具身视频特征流路径")
    parser.add_argument("--allow_random_frontend", action="store_true", help="Developer-only smoke test mode when no Stage 1 checkpoint exists")
    parser.add_argument("--sequence_length", type=int, default=1, help="每个环境样本读取的连续帧窗口长度")
    parser.add_argument("--frame_stride", type=int, default=1, help="连续帧窗口内的采样间隔")
    parser.add_argument("--index_all_frames", action="store_true", help="为每个可用起点建立样本，用于长时序窗口训练")
    return parser.parse_args()

class GenerativeSpatialBrainAC(nn.Module):
    """
    GSBS-Agent 大脑中枢（Actor-Critic 架构类）。
    挂载本地自回归语言模型底座，提供离散空间符号到 Policy / Value 梯度的原型闭环。
    """
    def __init__(self, base_model_name_or_path, coord_vocab_size=100, codebook_size=1024):
        super().__init__()
        from transformers import GPT2LMHeadModel, GPT2Tokenizer

        self.tokenizer = GPT2Tokenizer.from_pretrained(base_model_name_or_path)
        self.llm = GPT2LMHeadModel.from_pretrained(base_model_name_or_path)
        config = self.llm.config
        # 补充缺少的 EOS padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.hidden_dim = getattr(config, "n_embd", getattr(config, "hidden_size", 768))
        self.coord_vocab_size = coord_vocab_size
        self.codebook_size = codebook_size
        self.sid_token_start = 0
        self.coord_token_start = codebook_size
        self.coord_token_end = self.coord_token_start + coord_vocab_size * 6
        self.coord_axes = {
            "x": 0,
            "y": 1,
            "z": 2,
            "sx": 3,
            "sy": 4,
            "sz": 5,
        }
        
        # 2. 扩展空间与物性 token 的 Embedding 层。
        self.sid_embeddings = nn.Embedding(codebook_size, self.hidden_dim)
        self.coord_embeddings = nn.Embedding(coord_vocab_size * 6, self.hidden_dim)
        
        # 3. PPO 专用 Actor-Critic 头部设计（共享 LLM 骨干特征）
        self.action_head = nn.Linear(self.hidden_dim, 5) # 5 个专属具身动作 Token 的 Logits (Actor)
        self.value_head = nn.Linear(self.hidden_dim, 1)  # 状态价值评估输出 (Critic)

    def _spatial_token_ids(self, full_context, device):
        ids = []
        for token in full_context.split():
            if token.startswith("sid_") and token[4:].isdigit():
                ids.append(self.sid_token_start + (int(token[4:]) % self.codebook_size))
            elif token.startswith(("x_", "y_", "z_", "sx_", "sy_", "sz_")):
                prefix, raw_value = token.rsplit("_", 1)
                try:
                    value = int(raw_value)
                except ValueError:
                    value = 0
                axis_idx = self.coord_axes[prefix]
                ids.append(self.coord_token_start + axis_idx * self.coord_vocab_size + (value % self.coord_vocab_size))

        if not ids:
            return None
        return torch.tensor(ids[:256], dtype=torch.long, device=device).unsqueeze(0)

    def _spatial_embeddings(self, spatial_ids):
        embeddings = []
        for token_id in spatial_ids.squeeze(0):
            token_id = int(token_id.item())
            if self.sid_token_start <= token_id < self.coord_token_start:
                embeddings.append(self.sid_embeddings.weight[token_id - self.sid_token_start])
            elif self.coord_token_start <= token_id < self.coord_token_end:
                embeddings.append(self.coord_embeddings.weight[token_id - self.coord_token_start])
        if not embeddings:
            return None
        return torch.stack(embeddings, dim=0).unsqueeze(0)

    def forward(self, memory_buffer_string, user_prompt, device):
        """
        前向传播：将长效记忆符号流转换为张量，解算 Policy Logits 与 State Value
        """
        # 1. 拼装结构化上下文
        full_context = (
            f"Current 3D Spatial Belief State:\n{memory_buffer_string}\n"
            f"User Instruction: {user_prompt}\n"
            f"Next Action:"
        )
        
        # 2. 通过底座模型 Tokenizer 编码为词表 ID 张量
        encodings = self.tokenizer(full_context, return_tensors="pt", padding=True, truncation=True, max_length=512)
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)
        input_embeddings = self.llm.get_input_embeddings()(input_ids)

        spatial_ids = self._spatial_token_ids(full_context, device)
        spatial_embeddings = self._spatial_embeddings(spatial_ids) if spatial_ids is not None else None
        if spatial_embeddings is not None:
            input_embeddings = torch.cat([input_embeddings, spatial_embeddings], dim=1)
            spatial_attention = torch.ones(
                (attention_mask.size(0), spatial_embeddings.size(1)),
                dtype=attention_mask.dtype,
                device=device,
            )
            attention_mask = torch.cat([attention_mask, spatial_attention], dim=1)
        
        # 3. 提取底座大模型的 Transformer 骨干网络最终隐状态 (Last Hidden State)
        transformer_outputs = self.llm.transformer(inputs_embeds=input_embeddings, attention_mask=attention_mask)
        last_hidden_state = transformer_outputs.last_hidden_state # [B, Seq_Len, Hidden_Dim]
        
        # 4. 聚合最后时序特征（Pooling / Last Token Feature）
        # 利用最后一个 Token 的隐状态代表整个时空记忆缓冲区的综合思绪
        last_token_feature = last_hidden_state[:, -1, :] # [B, Hidden_Dim]
        
        # 5. 同时吐出 Actor 与 Critic 的预测矩阵，保证共享同一个大脑的语义梯度
        action_logits = self.action_head(last_token_feature) # [B, 5]
        state_value = self.value_head(last_token_feature).squeeze(-1) # [B]
        
        return action_logits, state_value

    def compute_spatial_uncertainty(self, action_logits):
        """
        利用当前动作分布信息熵（Entropy）作为主动感知原型的不确定性近似。
        """
        probs = F.softmax(action_logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        return entropy.mean().item()


def compute_environment_reward(action_idx, brain_entropy, config):
    """
    原型奖励函数（根据不确定性与动作的对齐性给出离线反馈）。
    """
    r_cfg = config['reward']
    thresh = config['active_perception']['uncertainty_threshold']
    
    # 0: [LOOK_CLOSELY], 1: [MOVE_LEFT], 2: [MOVE_RIGHT], 3: [MOVE_FORWARD], 4: [EXECUTE_GRASP]
    if brain_entropy > thresh and action_idx == 4:
        # 不确定性高却执行抓取类动作 -> 给予惩罚。
        reward = r_cfg['high_entropy_action_penalty'] + r_cfg['action_fail_penalty']
    elif brain_entropy > thresh and action_idx == 0:
        # 不确定性高时选择主动感知 -> 扣除工具成本并给出原型信息增益奖励。
        reward = r_cfg['heavy_tool_call_penalty'] + 1.5
    elif brain_entropy <= thresh and action_idx == 4:
        # 不确定性低时执行抓取类动作 -> 原型成功奖励。
        reward = r_cfg['task_success_reward']
    else:
        # 巡航探索的常规负向时间惩罚。
        reward = -0.1
        
    return reward


def _tail_step_scalar(value):
    if isinstance(value, torch.Tensor):
        if value.dim() >= 2:
            return value[:, -1]
        return value
    if isinstance(value, list):
        if value and isinstance(value[0], (list, tuple)):
            last_step = value[-1]
            return last_step[0] if last_step else ""
        return value
    return value


def _tail_step_action(value):
    if isinstance(value, torch.Tensor):
        if value.dim() >= 3:
            return value[:, -1]
        return value
    return value


def _batch_scalar_flag(batch_data, name):
    value = batch_data.get(name, False)
    if isinstance(value, torch.Tensor):
        return bool(value.reshape(-1)[0].item())
    if isinstance(value, (list, tuple)):
        return bool(value[0]) if value else False
    return bool(value)


def _batch_prompt(batch_data, default_prompt=""):
    instruction = batch_data.get("language_instruction", "")
    instruction = _tail_step_scalar(instruction)
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0] if instruction else ""
    if isinstance(instruction, bytes):
        instruction = instruction.decode("utf-8", errors="replace")
    instruction = str(instruction).strip()
    return instruction or default_prompt


def _first_batch_string(value):
    if isinstance(value, (list, tuple)):
        return _first_batch_string(value[0]) if value else ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _reward_from_batch(batch_data, sampled_action, brain_entropy, config, device):
    reward_valid = batch_data.get("reward_valid")
    has_valid_reward = _batch_scalar_flag(batch_data, "has_reward")
    if reward_valid is not None:
        has_valid_reward = bool(_tail_step_scalar(reward_valid).reshape(-1)[0].item())
    if has_valid_reward and "reward" in batch_data:
        reward = _tail_step_scalar(batch_data["reward"]).to(device).float().reshape(-1)
        return reward[:1], float(reward[0].item()), "oxe_reward"

    reward = compute_environment_reward(sampled_action.item(), brain_entropy, config)
    reward_tensor = torch.tensor([reward], dtype=torch.float32, device=device)
    return reward_tensor, float(reward), "prototype_entropy"


def _action_part_starts(action_schema):
    try:
        schema = json.loads(_first_batch_string(action_schema))
    except (TypeError, json.JSONDecodeError):
        return {}

    part_map = {}
    for part in schema.get("parts", []):
        key = part.get("key", "")
        if key:
            part_map[key] = (int(part.get("start", 0)), int(part.get("dim", 0)))
    return part_map


def _discretize_robot_action(batch_data, num_actions=5, device=None):
    if not _batch_scalar_flag(batch_data, "has_robot_action") or "robot_action" not in batch_data:
        return None

    action = _tail_step_action(batch_data["robot_action"]).float()
    mask = _tail_step_action(batch_data.get("robot_action_mask", torch.ones_like(action, dtype=torch.bool))).bool()
    if action.dim() == 1:
        action = action.unsqueeze(0)
        mask = mask.unsqueeze(0)
    valid_dims = mask.sum(dim=-1)
    if int(valid_dims.max().item()) == 0:
        return None

    labels = torch.zeros(action.shape[0], dtype=torch.long, device=action.device)
    part_map = _action_part_starts(batch_data.get("action_schema", ""))
    xyz_start, xyz_dim = part_map.get("steps/action/world_vector", (0, min(3, action.shape[1])))
    xyz_end = min(xyz_start + xyz_dim, action.shape[1])
    translational = torch.where(
        mask[:, xyz_start:xyz_end],
        action[:, xyz_start:xyz_end],
        torch.zeros_like(action[:, xyz_start:xyz_end]),
    )
    trans_mag = translational.abs().sum(dim=-1)
    labels = torch.where(trans_mag > 1e-4, torch.full_like(labels, 3), labels)

    gripper_spec = part_map.get("steps/action/open_gripper") or part_map.get("steps/action/gripper_closedness_action")
    if gripper_spec is not None:
        grip_idx = min(gripper_spec[0], action.shape[1] - 1)
        gripper = action[:, grip_idx]
        gripper_valid = mask[:, grip_idx]
        labels = torch.where(gripper_valid & (gripper > 0.5), torch.full_like(labels, 4), labels)
    elif _first_batch_string(batch_data.get("action_schema", "")).find('"type": "flat"') >= 0 and action.shape[1] >= 7:
        gripper = action[:, 6]
        gripper_valid = mask[:, 6]
        labels = torch.where(gripper_valid & (gripper > 0.5), torch.full_like(labels, 4), labels)
    elif action.shape[1] >= 1 and action.shape[1] <= num_actions:
        last_idx = torch.clamp(valid_dims - 1, min=0).long()
        last_value = action.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        labels = torch.where((valid_dims > 0) & (last_value > 0.5), torch.full_like(labels, 4), labels)

    if device is not None:
        labels = labels.to(device)
    return labels[:1]


def _get_checkpoint_arg(checkpoint_state, name, default):
    if not checkpoint_state:
        return default
    ckpt_args = checkpoint_state.get("args")
    return getattr(ckpt_args, name, default)


def _resolve_frontend_kwargs(config, checkpoint_state=None):
    frontend_cfg = config["frontend"]
    # A checkpoint created by Stage 1 is the source of truth for architecture
    # dimensions, because changing SID length or slot count changes tensor shapes.
    return {
        "num_slots": int(_get_checkpoint_arg(checkpoint_state, "num_slots", frontend_cfg.get("num_slots", 12))),
        "slot_dim": int(_get_checkpoint_arg(checkpoint_state, "slot_dim", frontend_cfg.get("slot_dim", 256))),
        "sid_length": int(_get_checkpoint_arg(checkpoint_state, "sid_length", frontend_cfg.get("sid_length", 6))),
        "codebook_size": int(_get_checkpoint_arg(checkpoint_state, "codebook_size", frontend_cfg.get("codebook_size", 1024))),
        "target_h": int(_get_checkpoint_arg(checkpoint_state, "img_size", frontend_cfg.get("img_size", 64))),
        "target_w": int(_get_checkpoint_arg(checkpoint_state, "img_size", frontend_cfg.get("img_size", 64))),
    }


def _load_local_stage1_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _normalize_slot_masks(mask_logits):
    masks = F.softplus(mask_logits) + 1e-8
    return masks / masks.sum(dim=1, keepdim=True)


def _select_time_step(batch_data, step_idx):
    step = {
        "frames": {},
        "siglip_features": batch_data["siglip_features"],
        "cam_intrinsics": batch_data["cam_intrinsics"],
        "cam_pose": batch_data["cam_pose"],
    }
    if batch_data["frames"]["rgb"].dim() == 5:
        for key in ("rgb", "depth", "normal"):
            step["frames"][key] = batch_data["frames"][key][:, step_idx]
        step["siglip_features"] = batch_data["siglip_features"][:, step_idx]
        step["cam_intrinsics"] = batch_data["cam_intrinsics"][:, step_idx]
        step["cam_pose"] = batch_data["cam_pose"][:, step_idx]
    else:
        for key in ("rgb", "depth", "normal"):
            step["frames"][key] = batch_data["frames"][key]
    return step


def main():
    args = parse_args()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    os.makedirs(os.path.dirname(config['frontend']['pretrained_weight_path']), exist_ok=True)
    if wandb is not None:
        wandb.init(project="ActiveSpatialIntelligence", name="Stage2_Brain_PPO_Prototype", config=config)
    else:
        print("wandb is not installed; continuing without experiment logging.")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 GSBS-Agent 大脑层 PPO 原型微调引擎启动。运行硬件: 【{device}】")
    
    checkpoint_state = None
    if os.path.exists(config['frontend']['pretrained_weight_path']):
        checkpoint_state = _load_local_stage1_checkpoint(
            config['frontend']['pretrained_weight_path'], device
        )
    frontend = ResidualQuantizerEngine(**_resolve_frontend_kwargs(config, checkpoint_state)).to(device)

    # 1. 实例化并强制“锁定”第一阶段的前端眼睛类
    if checkpoint_state is not None:
        frontend.load_state_dict(checkpoint_state["model_state_dict"])
        print("🔒 已挂载第一阶段预训练模型权重，并冻结前端 [Slot-RVQ 物理码本]。")
    elif args.allow_random_frontend:
        print("⚠️ Developer-only mode: no Stage 1 checkpoint found, using a random frontend for smoke testing.")
    else:
        raise FileNotFoundError(
            "Stage 1 frontend checkpoint is required for Stage 2 training. "
            "Use --allow_random_frontend only for non-scientific smoke tests."
        )
        
    frontend.eval()
    for param in frontend.parameters():
        param.requires_grad = False # 强行拦截梯度，防止表征漂移
        
    # 3. 实例化 Actor-Critic 原型生成式大脑
    agent_cfg = config.get('agent_brain', {})
    brain_agent = GenerativeSpatialBrainAC(
        base_model_name_or_path=agent_cfg.get('base_llm_name', 'weights/gpt2'),
        coord_vocab_size=config['frontend']['coord_vocab_size'],
        codebook_size=config['frontend'].get('codebook_size', 1024),
    ).to(device)
    
    # 4. 配置优化器 (微小学习率更新大模型大脑，保护语言通用泛化先验)
    optimizer = torch.optim.AdamW(brain_agent.parameters(), lr=float(config['ppo']['actor_lr']))
    
    # 5. 加载标准多模态环境数据流
    env_dataset = EmbodiedSpatialDataset(
        h5_path=args.h5_env_path,
        is_training=True,
        sequence_length=args.sequence_length,
        frame_stride=args.frame_stride,
        index_all_frames=args.index_all_frames,
    )
    env_dataloader = DataLoader(env_dataset, batch_size=1, shuffle=True, num_workers=2)
    print(
        f"🎮 具身虚拟环境注入成功。样本数: 【{len(env_dataset)}】 | "
        f"sequence_length={args.sequence_length}, frame_stride={args.frame_stride}"
    )
    
    clip_ratio = config['ppo']['clip_ratio']
    behavior_clone_coef = float(config['ppo'].get('behavior_clone_coef', 0.1))
    
    # --- 🚀 主控制流：PPO 核心强化学习策略训练循环 ---
    print("🚀 PPO 原型训练循环启动，开始执行离线动作策略更新。")
    try:
        for epoch in range(1, config['ppo']['epochs'] + 1):
            brain_agent.train()
            epoch_policy_loss = 0.0
            epoch_value_loss = 0.0
            
            progress_bar = tqdm(env_dataloader, desc=f"🧠 PPO Iter {epoch}/{config['ppo']['epochs']}", leave=False)
            
            for batch_idx, batch_data in enumerate(progress_bar):
                memory_buffer = SpatiotemporalMemoryBuffer(
                    coord_vocab_size=config['frontend']['coord_vocab_size'],
                    spatial_bounds=(config['frontend']['min_bound'], config['frontend']['max_bound'])
                )
                sequence_steps = batch_data["frames"]["rgb"].shape[1] if batch_data["frames"]["rgb"].dim() == 5 else 1
                memory_string_protocol = ""

                # 读取并处理多模态要素
                for step_idx in range(sequence_steps):
                    step_data = _select_time_step(batch_data, step_idx)
                    rgb = step_data["frames"]["rgb"].to(device)
                    depth = step_data["frames"]["depth"].to(device)
                    normal = step_data["frames"]["normal"].to(device)
                    siglip = step_data["siglip_features"].to(device)
                    K = step_data["cam_intrinsics"].to(device)
                    T_pose = step_data["cam_pose"].to(device)

                    # 步骤 A：过前端抽取 SID 离散特征图
                    with torch.no_grad():
                        front_outputs = frontend(rgb, depth, normal, siglip)
                        
                    # 步骤 B：按时间步更新 System 2 记忆，窗口末端状态送入大脑层
                    memory_string_protocol = memory_buffer.update_buffer_and_extract_tokens(
                        sid_tokens=front_outputs["sid_tokens"],
                        recon_masks=_normalize_slot_masks(front_outputs["recon_masks"]),
                        depth_map=depth, cam_intrinsics=K, cam_pose=T_pose
                    )
                
                user_prompt = _batch_prompt(batch_data)

                # 步骤 C：PPO 动作采样与旧策略对数概率锁定 (Rollout Step)
                # 第一次前向传播：获取旧策略输出
                with torch.no_grad():
                    old_action_logits, old_state_value = brain_agent(memory_string_protocol, user_prompt, device)
                    brain_entropy = brain_agent.compute_spatial_uncertainty(old_action_logits)
                    
                    action_probs = F.softmax(old_action_logits, dim=-1)
                    action_dist = torch.distributions.Categorical(action_probs)
                    sampled_action = action_dist.sample() # 采样具体动作 Token ID
                    behavior_label = _discretize_robot_action(batch_data, num_actions=5, device=device)
                    action_for_update = behavior_label if behavior_label is not None else sampled_action
                    log_prob_old = action_dist.log_prob(action_for_update)
                    
                # 步骤 D：优先使用 OXE 原始 reward；没有真实字段时才回退到原型奖励。
                reward_tensor, reward, reward_source = _reward_from_batch(
                    batch_data, action_for_update, brain_entropy, config, device
                )
                
                # 步骤 E：PPO 风格策略优化阶段
                # 第二次前向传播：带梯度参与，计算全新 Policy 与 Value
                current_action_logits, current_state_value = brain_agent(memory_string_protocol, user_prompt, device)
                current_action_dist = torch.distributions.Categorical(F.softmax(current_action_logits, dim=-1))
                log_prob_new = current_action_dist.log_prob(action_for_update)
                
                # 计算重要性采样概率比率 r(t) = π_new / π_old
                ratio = torch.exp(log_prob_new - log_prob_old)
                
                # 计算单步优势估计 (prototype advantage estimate)
                advantage = reward_tensor - current_state_value.detach()
                
                # 解算 PPO 双轨裁剪损失函数 (Clipped Surrogate Loss)
                surr1 = ratio * advantage
                surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantage
                policy_loss = -torch.min(surr1, surr2).mean() # 负号代表执行梯度上升最大化累积期望
                
                # 解算 Critic 价值网络的均方误差误差梯度损失 (Value MSE Loss)
                value_loss = F.mse_loss(current_state_value, reward_tensor)
                
                if behavior_label is not None:
                    behavior_clone_loss = F.cross_entropy(current_action_logits, behavior_label)
                else:
                    behavior_clone_loss = current_action_logits.new_tensor(0.0)

                # 联合总损失合并反向传导，只微调生成式大脑层。
                total_ppo_loss = policy_loss + 0.5 * value_loss + behavior_clone_coef * behavior_clone_loss
                
                optimizer.zero_grad()
                total_ppo_loss.backward()
                
                # 执行梯度截断，降低原型训练不稳定性。
                torch.nn.utils.clip_grad_norm_(brain_agent.parameters(), max_norm=0.5)
                optimizer.step()
                
                epoch_policy_loss += policy_loss.item()
                epoch_value_loss += value_loss.item()
                
                progress_bar.set_postfix({
                    "P_Loss": f"{policy_loss.item():.4f}",
                    "BC": f"{behavior_clone_loss.item():.4f}",
                    "R": f"{reward:.2f}",
                    "R_src": reward_source,
                    "Ent": f"{brain_entropy:.2f}"
                })
                
                # 定期向云端打点
                global_step = (epoch - 1) * len(env_dataloader) + batch_idx
                if global_step % 5 == 0:
                    if wandb is not None:
                        wandb.log({
                            "ppo/policy_loss": policy_loss.item(),
                            "ppo/value_loss": value_loss.item(),
                            "ppo/ratio": ratio.item(),
                            "ppo/advantage": advantage.item(),
                            "ppo/environment_reward": reward,
                            "ppo/reward_source": reward_source,
                            "ppo/behavior_clone_loss": behavior_clone_loss.item(),
                            "ppo/brain_spatial_entropy": brain_entropy,
                            "ppo/action_token_id": action_for_update.item()
                        }, step=global_step)
                    
            # 💡 注意：这一句 print 刚好对应 batch_data 循环（progress_bar）结束的外部对齐！
            print(f"📊 PPO Epoch {epoch} 结束 ──> 均值 Policy_Loss: {epoch_policy_loss/len(env_dataloader):.5f} | Value_Loss: {epoch_value_loss/len(env_dataloader):.5f}")
            
            # 定期对全局进行大脑 Policy 权重镜像快照保存
            latest_brain_path = os.path.join(os.path.dirname(config['frontend']['pretrained_weight_path']), "gsbs_brain_ppo_latest.pth")
            torch.save({"brain_state_dict": brain_agent.state_dict(), "config": config, "epoch": epoch}, latest_brain_path)
            print(f"💾 最新策略权重已保存于: {latest_brain_path}")

            if epoch % 5 == 0:
                brain_save_path = os.path.join(os.path.dirname(config['frontend']['pretrained_weight_path']), f"gsbs_brain_ppo_epoch_{epoch}.pth")
                torch.save({"brain_state_dict": brain_agent.state_dict(), "config": config, "epoch": epoch}, brain_save_path)
                print(f"💾 阶段性策略权重已保存于: {brain_save_path}")
                
    except KeyboardInterrupt:
        print("\n🛑 强化学习控制流被手动打断，正在紧急保存现场权重状态...")
        
    finally:
        if wandb is not None:
            wandb.finish()
        print("🏁 第二阶段 PPO 原型策略微调流程关闭。")

if __name__ == "__main__":
    main()
