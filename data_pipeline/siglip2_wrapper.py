import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, AutoModel
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIGLIP_MODEL = REPO_ROOT / "weights" / "siglip-base-patch16-224"

class SigLIP2FeatureExtractor(nn.Module):
    """
    SigLIP2 区域级语义特征提取器 (Google Big Vision / Transformers 兼容)。
    将图片输入提取为 [B, 768, H, W] 的密集语义网格。
    """
    def __init__(self, model_id=None, device="cuda"):
        super().__init__()
        self.device = device
        model_id = str(model_id or DEFAULT_SIGLIP_MODEL)
        # 使用 transformers 官方支持的 SigLIP 模型
        print(f"Loading SigLIP model from {model_id} ...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device)
        self.model.eval()
        
        self.vision_model = self.model.vision_model
        
    @torch.no_grad()
    def extract_dense_features(self, images):
        """
        Args:
            images: List of PIL Images or [B, C, H, W] Tensor (normalized 0-1)
        Returns:
            dense_features: [B, C, H_map, W_map]
        """
        # 如果传入的是 Tensor，需要转回 PIL 或者直接匹配 Processor
        if isinstance(images, torch.Tensor):
            images = [Image.fromarray((img.permute(1,2,0).cpu().numpy() * 255).astype("uint8")) for img in images]
            
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        
        # 提取 Vision Model 的特征
        vision_outputs = self.vision_model(**inputs, output_hidden_states=True)
        
        # 获取最后一层的 Patch 特征，忽略 cls token (如果有的话，SigLIP 可能使用 GAP)
        # SigLIP 没有 CLS token，直接是 patch 序列
        sequence_output = vision_outputs.last_hidden_state # [B, num_patches, hidden_dim]
        
        B, N, D = sequence_output.shape
        H_map = int(N ** 0.5)
        W_map = H_map
        
        # 重塑为二维特征图 [B, D, H_map, W_map]
        dense_features = sequence_output.view(B, H_map, W_map, D).permute(0, 3, 1, 2).contiguous()
        
        return dense_features
