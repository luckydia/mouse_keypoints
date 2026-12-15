"""EfficientNet-B0 backbone + linear regression head for keypoint prediction."""

from __future__ import annotations
import torch
import torch.nn as nn
import torchvision.models as models


class EffNetKeypointRegressor(nn.Module):
    """Predicts num_keypoints (x, y) values from an image of any size.

    grad_from freezes EfficientNet feature blocks with index below it,
    so only the later blocks+regressor head are fine-tuned.

    An adaptive average pool fixes the feature map to pool_size x pool_size
    before the linear head, so the head no longer depends on the input size.
    Pooling to a grid (not 1x1) keeps spatial layout, which regression needs.
    At 96x96 input the map is already 3x3, so the pool changes nothing there.
    """

    def __init__(self, num_keypoints: int = 76, grad_from: int = 3, pretrained: bool = True, pool_size: int = 3):
        super().__init__()
        self.effnet = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)

        for name, param in self.effnet.features.named_parameters():
            if int(name.split(".")[0]) < grad_from:
                param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        self.regressor = nn.Sequential(
            nn.Dropout(p=0.6),
            nn.Linear(1280 * pool_size * pool_size, num_keypoints),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.effnet.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.regressor(x)
