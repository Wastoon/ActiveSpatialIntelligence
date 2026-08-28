# models/agent_brain.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class GenerativeSpatialBrain(nn.Module):
    """
    GSBS-Agent 的 System 1 生成式空间推理器（大模型大脑层）。
    职责：
    1. 动态挂载并融合 [长期空间记忆 Token 串] 与 [人类文本 Prompt]。
    2. 通过 Token 预测熵近似表达空间不确定性。
    3. 输出动作候选：触发主动感知（Active Perception）或执行低层连续控制/VQA 回答。
    """
    def __init__(self, base_llm_model, coord_vocab_size=100, codebook_size=1024):
        """
        Args:
            base_llm_model (nn.Module): 底座大语言模型（如自回归的 Transformer Decoder）
            coord_vocab_size (int): 几几何量化格子数 (0-99)
            codebook_size (int): 前端 RVQ 码本尺寸 (0-1023)
        """
        super().__init__()
        self.llm = base_llm_model
        self.hidden_dim = base_llm_model.config.hidden_size if hasattr(base_llm_model, 'config') else 768
        self.coord_vocab_size = coord_vocab_size
        self.codebook_size = codebook_size
        self.spatial_token_start = 50000
        self.sid_token_start = self.spatial_token_start
        self.coord_token_start = self.sid_token_start + codebook_size
        self.coord_token_end = self.coord_token_start + coord_vocab_size * 6
        self.coord_axes = {
            "x": 0,
            "y": 1,
            "z": 2,
            "sx": 3,
            "sy": 4,
            "sz": 5,
        }
        
        # 扩展大模型词表嵌入，用于承载 SID 与量化几何 token。
        self.sid_embeddings = nn.Embedding(codebook_size, self.hidden_dim)
        self.coord_embeddings = nn.Embedding(coord_vocab_size * 6, self.hidden_dim) # 覆盖 x, y, z, sx, sy, sz 的量化嵌入
        
        # 特殊主动感知动作 Token 的映射（Action Tokens Space）
        self.action_tokens = {
            "[LOOK_CLOSELY]": 0,
            "[MOVE_LEFT]": 1,
            "[MOVE_RIGHT]": 2,
            "[MOVE_FORWARD]": 3,
            "[EXECUTE_GRASP]": 4
        }
        self.action_head = nn.Linear(self.hidden_dim, len(self.action_tokens))
        self.text_fallback = nn.Embedding(50000, self.hidden_dim)

    def _encode_coord_token(self, token):
        prefix, raw_value = token.rsplit("_", 1)
        axis_idx = self.coord_axes[prefix]
        try:
            value = int(raw_value)
        except ValueError:
            value = 0
        value = value % self.coord_vocab_size
        return self.coord_token_start + axis_idx * self.coord_vocab_size + value

    def _context_to_input_ids(self, full_context, device):
        vocab_size = getattr(getattr(self.llm, "config", None), "vocab_size", 50000)
        ids = []
        for token in full_context.split():
            if token.startswith("sid_") and token[4:].isdigit():
                ids.append(self.sid_token_start + (int(token[4:]) % self.codebook_size))
            elif token.startswith(("x_", "y_", "z_", "sx_", "sy_", "sz_")):
                ids.append(self._encode_coord_token(token))
            else:
                stable_id = sum(token.encode("utf-8")) % max(1, min(vocab_size, 50000))
                ids.append(stable_id)

        if not ids:
            ids = [0]
        ids = ids[:512]
        return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    def _inject_special_spatial_embeddings(self, input_ids, text_embeddings):
        """
        在底层将特定的虚拟空间 Token ID 替换为我们专属训练出来的 3D 空间几何与物性 Embedding，
        建立语言空间与物理度量空间的可训练接口。
        """
        # 克隆原始 embeddings 以避免就地修改错误
        mixed_embeddings = text_embeddings.clone()

        sid_mask = (input_ids >= self.sid_token_start) & (input_ids < self.coord_token_start)
        if sid_mask.any():
            sid_indices = input_ids[sid_mask] - self.sid_token_start
            mixed_embeddings[sid_mask] = self.sid_embeddings(sid_indices)

        coord_mask = (input_ids >= self.coord_token_start) & (input_ids < self.coord_token_end)
        if coord_mask.any():
            coord_indices = input_ids[coord_mask] - self.coord_token_start
            mixed_embeddings[coord_mask] = self.coord_embeddings(coord_indices)

        return mixed_embeddings

    def compute_spatial_uncertainty(self, logits, target_tokens):
        """
        利用 Token 自回归解码的 Perplexity 近似表达空间信念不确定性（Uncertainty）。
        """
        # logits: [Batch, Sequence_Length, Vocab_Size]
        # target_tokens: [Batch, Sequence_Length]
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target_tokens.view(-1), reduction='none')
        loss = loss.view(target_tokens.size())
        
        # 计算特定空间度量或物性 Token 区域的平均信息熵（Entropy）
        perplexity = torch.exp(loss.mean(dim=-1))
        return perplexity

    def forward(self, memory_buffer_string, user_prompt, target_actions=None):
        """
        大模型前向传播的主推理闭环
        Args:
            memory_buffer_string (str): 模块 3 实时生成的 XML 长期空间记忆 Token 符号流
            user_prompt (str): 下游任务指令文本 (如 "帮我拿茶几上的杯子")
            target_actions (Tensor): 强化学习训练（PPO）时的专家轨迹动作标签
        """
        # 1. 组装输入 prompt 骨架
        # 将长效空间记忆作为结构化背景输入模型。
        full_context = (
            f"Current 3D Spatial Belief State (Unified Tokens Memory):\n"
            f"{memory_buffer_string}\n"
            f"User Instruction: {user_prompt}\n"
            f"Thinking Process & Next Action:"
        )
        
        device = next(self.parameters()).device
        input_ids = self._context_to_input_ids(full_context, device)

        if hasattr(self.llm, 'get_input_embeddings'):
            vocab_size = self.llm.config.vocab_size
            base_ids = input_ids.clamp(max=vocab_size - 1)
            text_embeddings = self.llm.get_input_embeddings()(base_ids)
            mixed_embeddings = self._inject_special_spatial_embeddings(input_ids, text_embeddings)
        else:
            base_ids = input_ids.clamp(max=self.text_fallback.num_embeddings - 1)
            text_embeddings = self.text_fallback(base_ids)
            mixed_embeddings = self._inject_special_spatial_embeddings(input_ids, text_embeddings)

        # 3. 大语言模型进行时空推理。
        try:
            llm_outputs = self.llm(inputs_embeds=mixed_embeddings, output_hidden_states=True)
        except TypeError:
            llm_outputs = self.llm(inputs_embeds=mixed_embeddings)
        if not hasattr(llm_outputs, 'logits'):
            raise RuntimeError("base_llm_model must return an object with a 'logits' tensor")
        logits = llm_outputs.logits
        if getattr(llm_outputs, "hidden_states", None):
            policy_feature = llm_outputs.hidden_states[-1][:, -1, :]
        elif hasattr(llm_outputs, "last_hidden_state"):
            policy_feature = llm_outputs.last_hidden_state[:, -1, :]
        else:
            policy_feature = mixed_embeddings[:, -1, :]
        action_logits = self.action_head(policy_feature)
        
        # 4. 如果处于强化学习训练阶段 (Stage 2 RL Fine-tune)，解算 Policy 损失
        loss = None
        if target_actions is not None:
            loss = F.cross_entropy(action_logits, target_actions)
            
        return {
            "action_logits": action_logits,
            "full_logits": logits,
            "policy_loss": loss
        }

    def generate_active_perception_loop(self, memory_buffer_string, user_prompt, uncertainty_threshold=2.5):
        """
        决策闭环：根据动作分布熵判断是否需要执行主动感知（Active Perception）。
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(memory_buffer_string, user_prompt)
            
            # 1. 抓取当前动作头分布的信息熵。
            # 在当前原型中，这近似表示模型对下一步动作的分歧程度。
            action_logits = outputs["action_logits"]
            probs = F.softmax(action_logits, dim=-1)
            entropy_score = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean().item()
            
            # 2. 主动推理条件状态机：用熵阈值选择动作。
            if entropy_score > uncertainty_threshold:
                # 空间记忆熵值过高（比如物体被挡住或离单目太远导致度量 Token 概率极为平缓）
                action_idx = self.action_tokens["[LOOK_CLOSELY]"]
                reasoning_thought = f"【空间信念熵值过高 (Entropy={entropy_score:.2f})，空间度量不确定，建议执行 [LOOK_CLOSELY] 重新观测状态。】"
            else:
                action_idx = self.action_tokens["[EXECUTE_GRASP]"]
                reasoning_thought = f"【动作分布熵低于阈值 (Entropy={entropy_score:.2f})，建议执行 [EXECUTE_GRASP]。】"
                
            return {
                "action": list(self.action_tokens.keys())[list(self.action_tokens.values()).index(action_idx)],
                "thought": reasoning_thought,
                "entropy": entropy_score
            }
