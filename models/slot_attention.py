# models/slot_attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SlotAttention(nn.Module):
    """
    完全自监督的物体发现（Object Discovery）核心机制。
    通过迭代竞争和注意力机制，将连续的空间-语义混合特征聚合为候选 Slot。
    """
    def __init__(self, num_slots, dim, iters=3, eps=1e-8):
        super().__init__()
        self.num_slots = num_slots
        self.dim = dim
        self.iters = iters
        self.eps = eps
        self.scale = dim ** -0.5

        # 投影像素特征为 Key 和 Value
        self.kv_proj = nn.Linear(dim, dim * 2, bias=False)
        # 投影 Slot 向量为 Query
        self.q_proj = nn.Linear(dim, dim, bias=False)
        
        # 状态更新循环网络
        self.gru = nn.GRUCell(dim, dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm_inputs = nn.LayerNorm(dim)
        self.norm_slots = nn.LayerNorm(dim)

    def forward(self, inputs, slots, return_attention=False):
        """
        Args:
            inputs: 融合后的特征图, 形状为 [B, H*W, dim]
            slots:  初始化的隐式插槽向量, 形状为 [B, num_slots, dim]
        Returns:
            slots:  吸附物体实例后的插槽特征, 形状为 [B, num_slots, dim]
        """
        b, n, d = inputs.shape
        inputs = self.norm_inputs(inputs)
        
        # 提取全图像素的 K, V
        k, v = self.kv_proj(inputs).chunk(2, dim=-1) # 各自形状为 [B, H*W, dim]
        
        # 迭代隐式竞争机制
        final_attention = None
        for _ in range(self.iters):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.q_proj(slots) # [B, num_slots, dim]
            
            # 计算 Slot 与每个像素特征的点乘相似度
            attn_logits = torch.bmm(q, k.transpose(1, 2)) * self.scale # [B, num_slots, H*W]
            
            # 💡 关键点：在 Slot 维度进行 Softmax。
            # 这意味着一个像素点如果被 Slot A 强烈吸引，分给 Slot B 的注意力就会变少，使 Slots 之间形成竞争。
            # Per-pixel competition map: it sums to one over slots and is
            # suitable for object-centric reconstruction masks.
            attn = F.softmax(attn_logits, dim=1)
            final_attention = attn
            
            # 加权聚合像素特征得到各 Slot 的更新量
            attn = attn + self.eps
            attn_norm = attn / attn.sum(dim=-1, keepdim=True)
            updates = torch.bmm(attn_norm, v) # [B, num_slots, dim]
            
            # 使用 GRUCell 平滑刷新 Slot 的时空状态
            slots = self.gru(updates.view(-1, d), slots_prev.view(-1, d))
            slots = slots.view(b, self.num_slots, d)
            slots = slots + self.mlp(slots)
            
        if return_attention:
            return slots, final_attention
        return slots
