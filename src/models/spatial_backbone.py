from __future__ import annotations
"""Spatial Baseline Convolutional Backbones for MRI Quality Assessment.

Implements lightweight 2D feature extractors (ResNet-18, ConvNeXt-Femto)
equipped with Cumulative Link Ordinal logit heads.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class SpatialMotionClassifier(nn.Module):
    """Standard 2D image-domain motion severity classifier."""

    def __init__(
        self,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        num_ordinal_classes: int = 3
    ):
        super().__init__()
        self.num_classes = num_ordinal_classes
        self.num_cuts = num_ordinal_classes - 1

        if backbone_name == "resnet18":
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                self.conv1.weight.copy_(base.conv1.weight.mean(dim=1, keepdim=True))
            
            self.encoder = nn.Sequential(
                self.conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
                base.avgpool
            )
            feature_dim = 512
        elif backbone_name == "efficientnet_b0":
            base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            fc = base.features[0][0]
            c1 = nn.Conv2d(1, fc.out_channels, kernel_size=fc.kernel_size, stride=fc.stride, padding=fc.padding, bias=False)
            with torch.no_grad():
                c1.weight.copy_(fc.weight.mean(dim=1, keepdim=True))
            base.features[0][0] = c1
            self.encoder = nn.Sequential(base.features, nn.AdaptiveAvgPool2d((1, 1)))
            feature_dim = 1280
        elif backbone_name in ("convnext_tiny", "convnext_femto"):
            base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
            fc = base.features[0][0]
            c1 = nn.Conv2d(1, fc.out_channels, kernel_size=fc.kernel_size, stride=fc.stride, padding=fc.padding)
            with torch.no_grad():
                c1.weight.copy_(fc.weight.mean(dim=1, keepdim=True))
                if fc.bias is not None:
                    c1.bias.copy_(fc.bias)
            base.features[0][0] = c1
            self.encoder = nn.Sequential(base.features, base.avgpool)
            feature_dim = 768
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Linear(128, self.num_cuts)
        )

        self.continuous_regressor = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor):
        # Input shape: (B, 1, H, W)
        feats = self.encoder(x).flatten(1)
        ordinal_logits = self.head(feats)
        quality_score = self.continuous_regressor(feats)
        return {
            "ordinal_logits": ordinal_logits,
            "quality_score": quality_score,
            "features": feats
        }
