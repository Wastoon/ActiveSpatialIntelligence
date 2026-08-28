import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialBroadcastDecoder(nn.Module):
    """
    完善的空间广播解码器（Spatial Broadcast Decoder）。
    通过反卷积（ConvTranspose2d）上采样，真正从 1x1 隐向量解出高分辨率细节。
    """
    def __init__(self, slot_dim=256, target_h=64, target_w=64, pixel_feature_dim=0):
        super().__init__()
        self.target_h = target_h
        self.target_w = target_w
        self.pixel_feature_dim = int(pixel_feature_dim)
        self.pixel_context_dim = 32 if self.pixel_feature_dim > 0 else 0
        
        if target_h < 8 or target_w < 8 or target_h % 8 != 0 or target_w % 8 != 0:
            raise ValueError(
                "target_h and target_w must be >= 8 and divisible by 8 so the "
                "three x2 decoder stages reach the requested resolution; "
                f"got {(target_h, target_w)}"
            )

        # Start at one eighth of the requested resolution.  The previous
        # fixed 8x8 grid silently generated 64x64 and then interpolated to
        # 112/224, which imposed a hard low-frequency bottleneck on RGB and
        # depth reconstructions.
        self.init_h = target_h // 8
        self.init_w = target_w // 8
        
        # 空间坐标网格生成器
        self.grid_y, self.grid_x = torch.meshgrid(
            torch.linspace(-1, 1, self.init_h),
            torch.linspace(-1, 1, self.init_w),
            indexing="ij"
        )
        self.grid = torch.stack([self.grid_x, self.grid_y], dim=0) # [2, init_h, init_w]
        
        self.pixel_context_proj = (
            nn.Sequential(
                nn.Conv2d(self.pixel_feature_dim, self.pixel_context_dim, kernel_size=1),
                nn.ReLU(),
            )
            if self.pixel_feature_dim > 0 else None
        )
        self.decoder_backbone = nn.Sequential(
            # [slot_dim + 2, 8, 8] -> [128, 16, 16]
            nn.ConvTranspose2d(slot_dim + 2 + self.pixel_context_dim, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # [128, 16, 16] -> [64, 32, 32]
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # [64, 32, 32] -> [64, 64, 64]
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            # 输出投影：RGB(3) + Mask(1) + π³ Depth(3) + π³ Normal(3)
            nn.Conv2d(64, 3 + 1 + 3 + 3, kernel_size=3, padding=1)
        )

    def forward(self, quantized_slots, pixel_features=None):
        if quantized_slots.dim() != 3:
            raise ValueError(
                f"quantized_slots must have shape [B, num_slots, D], got {tuple(quantized_slots.shape)}"
            )
        B, num_slots, D = quantized_slots.shape
        expected_in_channels = D + 2 + self.pixel_context_dim
        if expected_in_channels != self.decoder_backbone[0].in_channels:
            raise ValueError(
                f"decoder input mismatch: expected {self.decoder_backbone[0].in_channels} channels, "
                f"got {expected_in_channels} from slot_dim={D} and pixel_context_dim={self.pixel_context_dim}"
            )
        device = quantized_slots.device
        
        # 1. 空间广播: [B*num_slots, D, init_h, init_w]
        x = quantized_slots.view(B * num_slots, D, 1, 1)
        x = x.repeat(1, 1, self.init_h, self.init_w)
        
        # 2. 拼入 2D 位置编码
        grid = self.grid.to(device).unsqueeze(0).repeat(B * num_slots, 1, 1, 1)
        x = torch.cat([x, grid], dim=1) # [B*num_slots, D+2, init_h, init_w]

        if self.pixel_context_proj is not None:
            if pixel_features is None or pixel_features.dim() != 4:
                raise ValueError(
                    "pixel_features must be [B, C, H, W] when pixel_feature_dim > 0"
                )
            if pixel_features.shape[0] != B or pixel_features.shape[1] != self.pixel_feature_dim:
                raise ValueError(
                    f"pixel_features must have shape [B, {self.pixel_feature_dim}, H, W], "
                    f"got {tuple(pixel_features.shape)}"
                )
            context = self.pixel_context_proj(pixel_features)
            context = F.interpolate(
                context, size=(self.init_h, self.init_w),
                mode="bilinear", align_corners=False,
            )
            context = context.unsqueeze(1).expand(-1, num_slots, -1, -1, -1)
            context = context.reshape(B * num_slots, self.pixel_context_dim, self.init_h, self.init_w)
            x = torch.cat([x, context], dim=1)
        
        # 3. 反卷积上采样解码
        output = self.decoder_backbone(x) # [B*num_slots, 10, H, W]
        out_h, out_w = output.shape[-2:]
        if (out_h, out_w) != (self.target_h, self.target_w):
            output = F.interpolate(
                output,
                size=(self.target_h, self.target_w),
                mode="bilinear",
                align_corners=False,
            )
        output = output.view(B, num_slots, 10, self.target_h, self.target_w)
        
        # RGB is part of the public reconstruction contract and the dataset
        # stores it in [0, 1].  Constrain it here instead of relying on a
        # visualization-time min/max stretch.
        recon_rgb = torch.sigmoid(output[:, :, :3, :, :])
        recon_masks = output[:, :, 3:4, :, :]
        recon_pi3_depth = output[:, :, 4:7, :, :]
        # Normals are predicted as bounded directions and re-normalized after
        # interpolation so their magnitude cannot become an accidental loss
        # signal.
        recon_pi3_normal = torch.tanh(output[:, :, 7:, :, :])
        recon_pi3_normal = F.normalize(recon_pi3_normal, dim=2, eps=1e-6)
        
        return recon_rgb, recon_masks, recon_pi3_depth, recon_pi3_normal
