"""
Transfer Learning Face Localization Model (PyTorch ResNet18 + Spatial 784x4 Bounding Box Head).

Why spatial-preserving pooling instead of Global Average Pooling?
  Global Average Pooling destroys (x, y) position information (great for classification, bad for
  localization). Using a 1x1 Conv (512 -> 16 channels) over the 7x7 spatial grid preserves exact
  (row, col) location in 16 * 7 * 7 = 784 spatial features fed directly into a 784 x 4 Linear head.

Architecture:
  Input RGB (3, 224, 224)
    -> Pretrained ResNet18 Backbone (layer1..layer4)  -> (B, 512, 7, 7)
    -> Spatial Bottleneck Conv2d(512 -> 16, 1x1) + BN + ReLU -> (B, 16, 7, 7)
    -> Flatten                                        -> 784 spatial features f (B, 784)
    -> Dropout(0.2) -> Linear(784, 4)                 [exact 784 x 4 weight matrix W + bias b]
    -> Sigmoid                                        -> [x1, y1, x2, y2] in [0, 1]
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class FaceLocalizerResNet18(nn.Module):
    SPATIAL_CHANNELS = 16
    GRID_SIZE = 7
    FEAT_DIM = SPATIAL_CHANNELS * GRID_SIZE * GRID_SIZE  # 784

    def __init__(self, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Spatial-preserving 1x1 bottleneck keeps exact 7x7 grid coordinates
        self.spatial_neck = nn.Sequential(
            nn.Conv2d(512, self.SPATIAL_CHANNELS, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.SPATIAL_CHANNELS),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        # Direct 784 x 4 regression matrix W + 4 biases b
        self.bbox_head = nn.Linear(self.FEAT_DIM, 4)

    def freeze_backbone(self) -> None:
        """Stage 1: Freeze ImageNet ResNet18 conv layers; train spatial neck + 784x4 head."""
        for module in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            for p in module.parameters():
                p.requires_grad = False
        for module in (self.spatial_neck, self.bbox_head):
            for p in module.parameters():
                p.requires_grad = True

    def unfreeze_top_blocks(self) -> None:
        """Stage 2: Unfreeze layer3 + layer4 alongside spatial neck + 784x4 head."""
        for module in (self.layer3, self.layer4, self.spatial_neck, self.bbox_head):
            for p in module.parameters():
                p.requires_grad = True

    def extract_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        layer4_map = self.layer4(h)               # (B, 512, 7, 7)
        neck_map = self.spatial_neck(layer4_map)  # (B, 16, 7, 7)
        flat = torch.flatten(neck_map, 1)         # (B, 784)
        return flat, neck_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat, _ = self.extract_features(x)
        logits = self.bbox_head(self.dropout(flat))
        return torch.sigmoid(logits)

    @torch.no_grad()
    def forward_with_inspector(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return exact 784 spatial features, 784x4 W, bias b, logits z, box coords, and 7x7 focus map."""
        self.eval()
        flat, neck_map = self.extract_features(x)
        logits = self.bbox_head(flat)
        coords = torch.sigmoid(logits)

        # 7x7 spatial activation intensity across the 16 spatial neck channels
        cam = neck_map.mean(dim=1).squeeze(0)  # (7, 7)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)

        return {
            "features": flat.squeeze(0),                  # (784,)
            "weights": self.bbox_head.weight.detach().T,  # (784, 4)
            "bias": self.bbox_head.bias.detach(),         # (4,)
            "logits": logits.squeeze(0),                  # (4,)
            "coords": coords.squeeze(0),                  # (4,)
            "spatial_map": cam,                           # (7, 7)
        }
