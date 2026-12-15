import torch
import torch.nn as nn
from transformers import AutoModel


MODEL_ID = "facebook/dinov2-with-registers-small"


class DINOv2KeypointDetector(nn.Module):
    def __init__(self, model_id=MODEL_ID, num_keypoints=38):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_id)

        for param in self.backbone.parameters():
            param.requires_grad = False

        hidden_dim = self.backbone.config.hidden_size
        self.num_registers = getattr(self.backbone.config, "num_register_tokens", 0)

        # 4x upsampling head (16x16 -> 32x32 -> 64x64)
        self.head = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_keypoints, kernel_size=1)
        )

    def forward(self, pixel_values):
        B, _, H, W = pixel_values.shape
        h_grid, w_grid = H // 14, W // 14

        with torch.no_grad():
            outputs = self.backbone(pixel_values)
            patch_tokens = outputs.last_hidden_state[:, 1 + self.num_registers :, :]

        # Reshape (B, N, D) -> (B, D, 16, 16)
        spatial_features = patch_tokens.transpose(1, 2).reshape(B, -1, h_grid, w_grid)

        # Predict heatmaps -> (B, K, 64, 64)
        return self.head(spatial_features)

