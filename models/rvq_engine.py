import torch
import torch.nn as nn
import torch.nn.functional as F
from models.slot_attention import SlotAttention
from models.spatial_decoder import SpatialBroadcastDecoder

class ResidualQuantizerEngine(nn.Module):
    """
    强化版 GSBS-Agent 前端引擎。
    修复了 RVQ 残差计算中的 STE 梯度断裂问题，及 Softmax NaN 风险。
    """
    def __init__(
        self,
        num_slots=12,
        slot_dim=256,
        sid_length=8,
        codebook_size=1024,
        target_h=64,
        target_w=64,
        slot_noise_std=0.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.sid_length = sid_length
        self.codebook_size = codebook_size
        self.slot_noise_std = float(slot_noise_std)
        if self.slot_noise_std < 0:
            raise ValueError("slot_noise_std must be >= 0")

        # Keep local RGB available to Slot Attention.  Without it, RGB
        # reconstruction must hallucinate appearance from semantic/depth
        # features and cannot be a meaningful one-sample overfit diagnostic.
        self.feature_projection = nn.Sequential(
            nn.Linear(3 + 768 + 3 + 3 + 2, slot_dim),
            nn.LayerNorm(slot_dim),
            nn.ReLU()
        )
        
        self.slots_mu = nn.Parameter(torch.randn(1, num_slots, slot_dim))
        # Keep the learned uncertainty for compatibility, but make noise an
        # explicit opt-in.  A deterministic default is essential for a useful
        # single-sample overfit diagnostic.
        self.slots_log_sigma = nn.Parameter(torch.full((1, num_slots, slot_dim), -4.0))
        self.slot_attention = SlotAttention(num_slots=num_slots, dim=slot_dim)
        
        self.semantic_align_head = nn.Linear(slot_dim, 768)
        
        self.rvq_layers = nn.ModuleList([
            nn.Embedding(codebook_size, slot_dim) for _ in range(sid_length)
        ])
        
        self.spatial_decoder = SpatialBroadcastDecoder(
            slot_dim=slot_dim, target_h=target_h, target_w=target_w,
        )

    def forward(
        self, rgb_img, pi3_depth, pi3_normal, siglip_features,
        temperature=1.0, quantization_strength=1.0,
    ):
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not 0.0 <= quantization_strength <= 1.0:
            raise ValueError(
                f"quantization_strength must be in [0, 1], got {quantization_strength}"
            )
        for name, value in (("rgb_img", rgb_img), ("pi3_depth", pi3_depth),
                            ("pi3_normal", pi3_normal), ("siglip_features", siglip_features)):
            if value.dim() != 4:
                raise ValueError(f"{name} must be a 4D BCHW tensor, got {tuple(value.shape)}")
            if not torch.is_floating_point(value):
                raise TypeError(f"{name} must be floating point, got {value.dtype}")
        B, _, H, W = rgb_img.shape
        if pi3_depth.shape[0] != B or pi3_normal.shape[0] != B:
            raise ValueError("rgb, depth, and normal batch sizes must match")
        if pi3_depth.shape[-2:] != (H, W) or pi3_normal.shape[-2:] != (H, W):
            raise ValueError("rgb, depth, and normal spatial sizes must match")
        if siglip_features.shape[0] != B or siglip_features.shape[-2:] != (H, W):
            raise ValueError(
                f"siglip_features must be [B, C, {H}, {W}], got {tuple(siglip_features.shape)}"
            )
        if pi3_depth.shape[1] != 3 or pi3_normal.shape[1] != 3 or siglip_features.shape[1] != 768:
            raise ValueError("expected depth/normal channels=3 and SigLIP channels=768")
        
        flat_rgb = rgb_img.permute(0, 2, 3, 1).reshape(B, H*W, -1)
        flat_siglip = siglip_features.permute(0, 2, 3, 1).reshape(B, H*W, -1)
        flat_depth = pi3_depth.permute(0, 2, 3, 1).reshape(B, H*W, -1)
        flat_normal = pi3_normal.permute(0, 2, 3, 1).reshape(B, H*W, -1)
        y = torch.linspace(-1.0, 1.0, H, device=rgb_img.device, dtype=rgb_img.dtype)
        x = torch.linspace(-1.0, 1.0, W, device=rgb_img.device, dtype=rgb_img.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        flat_coords = torch.stack((xx, yy), dim=-1).reshape(1, H * W, 2).expand(B, -1, -1)
        
        mixed_features = torch.cat([flat_rgb, flat_siglip, flat_depth, flat_normal, flat_coords], dim=-1)
        projected_feats = self.feature_projection(mixed_features)
        
        if self.training and self.slot_noise_std > 0:
            slots_sigma = torch.exp(self.slots_log_sigma).clamp_max(1.0)
            noise = torch.randn_like(self.slots_mu) * slots_sigma * self.slot_noise_std
        else:
            noise = torch.zeros_like(self.slots_mu)
        slots = self.slots_mu + noise
        slots = slots.repeat(B, 1, 1)
        object_slots, slot_attention = self.slot_attention(
            projected_feats, slots, return_attention=True
        )
        
        pre_quant_aligned_features = self.semantic_align_head(object_slots)
        
        sid_tokens = []
        quantized_slots = torch.zeros_like(object_slots)
        residual = object_slots
        commitment_loss = 0.0
        
        for i, layer in enumerate(self.rvq_layers):
            codebook = layer.weight
            dist = torch.cdist(residual, codebook.unsqueeze(0))
            
            # 🚨 隐患二修复：数值稳定化，减去最小距离防止 Softmax 下溢导致 NaN
            dist_stable = dist - torch.min(dist, dim=-1, keepdim=True)[0]
            
            if self.training:
                soft_probs = F.softmax(-dist_stable / temperature, dim=-1)
                layer_quantized_soft = torch.matmul(soft_probs, codebook)
                token_ids = torch.argmax(soft_probs, dim=-1)
                layer_quantized_hard = layer(token_ids)
                
                # 🚨 隐患一修复：训练与推理分布断层 (Train-Test Skew)
                # 前向传播使用 hard 特征，反向传播使用 soft 特征
                layer_quantized_ste = layer_quantized_soft + (layer_quantized_hard - layer_quantized_soft).detach()
                # The forward residual must be identical in train and eval.
                # STE supplies soft gradients while the actual residual uses
                # the hard selected code.
                layer_quantized_for_res = layer_quantized_hard.detach()
            else:
                token_ids = torch.argmin(dist_stable, dim=-1)
                layer_quantized_hard = layer(token_ids)
                
                # 🚨 隐患三修复：正确的硬量化 STE (Straight-Through Estimator)
                # 前向为 layer_quantized_hard，反向为 residual
                layer_quantized_ste = residual + (layer_quantized_hard - residual).detach()
                layer_quantized_for_res = layer_quantized_hard.detach()
            
            sid_tokens.append(token_ids)
            
            # 承诺损失 (Commitment Loss)
            commitment_loss += (
                F.mse_loss(residual.detach(), layer_quantized_for_res)
                + 0.25 * F.mse_loss(residual, layer_quantized_for_res)
            )
            
            # 累加量化特征传给 Decoder
            quantized_slots = quantized_slots + layer_quantized_ste
            
            # 残差更新
            residual = residual - layer_quantized_for_res
            
        sid_tokens = torch.stack(sid_tokens, dim=-1)
        
        decoder_slots = object_slots + quantization_strength * (quantized_slots - object_slots)
        recon_rgb, decoder_mask_logits, recon_pi3_depth, recon_pi3_normal = self.spatial_decoder(
            decoder_slots
        )
        # Use the encoder's actual competition map for fusion. The decoder
        # mask remains available for diagnostics, but an independent mask head
        # must not silently replace object assignments during training.
        recon_masks = slot_attention.view(B, self.num_slots, 1, H, W)
        
        return {
            "sid_tokens": sid_tokens,
            "pre_quant_features": pre_quant_aligned_features,
            "quantized_slots": quantized_slots,
            "object_slots": object_slots,
            "quantization_strength": rgb_img.new_tensor(float(quantization_strength)),
            "recon_rgb": recon_rgb,
            "recon_masks": recon_masks,
            "slot_attention": recon_masks,
            "decoder_mask_logits": decoder_mask_logits,
            "recon_pi3_depth": recon_pi3_depth,
            "recon_pi3_normal": recon_pi3_normal,
            "commitment_loss": commitment_loss
        }
