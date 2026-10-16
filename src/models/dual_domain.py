from __future__ import annotations
"""Physics-Informed Dual-Domain Network for MRI Quality Assessment.

Fuses spatial image morphology with log-magnitude 2D Fast Fourier Transform
spectra to identify phase-encoding trajectory discontinuities and edge ringing.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, Dict, Any, Optional


class FrequencyStream(nn.Module):
    """Lightweight convolutional stream processing normalized log-magnitude k-space spectra."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.norm = nn.InstanceNorm2d(1, affine=False)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, out_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, kspace_mag: torch.Tensor) -> torch.Tensor:
        # Input shape: (B, 1, H, W)
        k_norm = self.norm(kspace_mag)
        return self.conv(k_norm).flatten(1)


class AdaptiveGatedFusion(nn.Module):
    """Dynamically balances spatial and frequency representations via feature gating.
    
    Computes a channel-wise gating factor alpha in (0, 1) to dynamically trade off
    spatial morphological features and Fourier frequency spectral features based on
    image SNR, blur, and motion signature.
    """

    def __init__(self, spatial_dim: int, freq_dim: int, embed_dim: int):
        super().__init__()
        self.proj_spatial = nn.Sequential(
            nn.Linear(spatial_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )
        self.proj_freq = nn.Sequential(
            nn.Linear(freq_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )
        # Context gate predicting dynamic weighting alpha in (0, 1)
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        self.out_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(0.2)

    def forward(self, h_spatial: torch.Tensor, h_freq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e_s = self.proj_spatial(h_spatial)
        e_f = self.proj_freq(h_freq)
        alpha = self.gate(torch.cat([e_s, e_f], dim=1))
        fused = alpha * e_s + (1.0 - alpha) * e_f
        return self.dropout(self.out_norm(fused)), alpha


class FrequencyMotionClassifier(nn.Module):
    """Frequency-only baseline evaluating log-magnitude k-space spectrum."""

    def __init__(self, out_dim: int = 128, num_ordinal_classes: int = 3):
        super().__init__()
        self.freq_stream = FrequencyStream(out_dim=out_dim)
        self.num_cuts = num_ordinal_classes - 1
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(out_dim, 64),
            nn.GELU(),
            nn.Linear(64, self.num_cuts)
        )
        self.continuous_head = nn.Sequential(
            nn.Linear(out_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, kspace_mag: torch.Tensor):
        feats = self.freq_stream(kspace_mag)
        ordinal_logits = self.head(feats)
        quality_score = self.continuous_head(feats)
        return {
            "ordinal_logits": ordinal_logits,
            "quality_score": quality_score,
            "features": feats
        }


class DualDomainMotionGate(nn.Module):
    """Dual-stream spatial and frequency fusion network with cumulative ordinal link."""

    def __init__(
        self,
        spatial_backbone: str = "resnet18",
        pretrained: bool = True,
        num_ordinal_classes: int = 3,
        embed_dim: int = 384
    ):
        super().__init__()
        self.num_classes = num_ordinal_classes
        
        # 1. Spatial image domain backbone
        if spatial_backbone == "resnet18":
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.spatial_conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                self.spatial_conv1.weight.copy_(base.conv1.weight.mean(dim=1, keepdim=True))
            
            self.spatial_backbone = nn.Sequential(
                self.spatial_conv1,
                base.bn1,
                base.relu,
                base.maxpool,
                base.layer1,
                base.layer2,
                base.layer3,
                base.layer4,
                base.avgpool
            )
            spatial_dim = 512
        elif spatial_backbone == "efficientnet_b0":
            base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            fc = base.features[0][0]
            c1 = nn.Conv2d(1, fc.out_channels, kernel_size=fc.kernel_size, stride=fc.stride, padding=fc.padding, bias=False)
            with torch.no_grad():
                c1.weight.copy_(fc.weight.mean(dim=1, keepdim=True))
            base.features[0][0] = c1
            self.spatial_backbone = nn.Sequential(base.features, nn.AdaptiveAvgPool2d((1, 1)))
            spatial_dim = 1280
        elif spatial_backbone in ("convnext_tiny", "convnext_femto"):
            base = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
            fc = base.features[0][0]
            c1 = nn.Conv2d(1, fc.out_channels, kernel_size=fc.kernel_size, stride=fc.stride, padding=fc.padding)
            with torch.no_grad():
                c1.weight.copy_(fc.weight.mean(dim=1, keepdim=True))
                if fc.bias is not None:
                    c1.bias.copy_(fc.bias)
            base.features[0][0] = c1
            self.spatial_backbone = nn.Sequential(base.features, base.avgpool)
            spatial_dim = 768
        else:
            raise ValueError(f"Unsupported spatial backbone: {spatial_backbone}")

        # 2. Frequency k-space log-magnitude stream
        freq_dim = 128
        self.freq_stream = FrequencyStream(out_dim=freq_dim)

        # 3. Adaptive Gated Cross-Domain Fusion layer
        self.fusion = AdaptiveGatedFusion(spatial_dim=spatial_dim, freq_dim=freq_dim, embed_dim=embed_dim)

        # 4. Ordinal cumulative logit head (predicts P(y > 0) and P(y > 1))
        self.num_cuts = num_ordinal_classes - 1
        self.ordinal_head = nn.Linear(embed_dim, self.num_cuts)
        
        # Continuous regression head (predicts continuous quality index Q in [0, 1])
        self.continuous_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, img_spatial: torch.Tensor, kspace_mag: torch.Tensor):
        """Forward pass.

        Args:
            img_spatial: (B, 1, H, W) normalized image intensity tensor.
            kspace_mag: (B, 1, H, W) log-magnitude 2D Fourier spectrum tensor.

        Returns:
            Dict containing:
            - ordinal_logits: (B, num_cuts) cumulative ordinal logits.
            - quality_score: (B, 1) predicted continuous diagnostic quality index Q.
            - embedding: (B, embed_dim) fused multimodal feature representation.
            - alpha_gate: (B, embed_dim) dynamic channel-wise gating balance factor.
        """
        h_spatial = self.spatial_backbone(img_spatial).flatten(1)
        h_freq = self.freq_stream(kspace_mag)

        h_fused, alpha = self.fusion(h_spatial, h_freq)

        ordinal_logits = self.ordinal_head(h_fused)
        quality_score = self.continuous_head(h_fused)

        return {
            "ordinal_logits": ordinal_logits,
            "quality_score": quality_score,
            "embedding": h_fused,
            "alpha_gate": alpha
        }


class GatedFrequencyStream(nn.Module):
    """Instance-Normalized 2D Fourier log-magnitude CNN stream."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.InstanceNorm2d(32, affine=True),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, out_dim),
        )

    def forward(self, kspace_mag: torch.Tensor) -> torch.Tensor:
        return self.net(kspace_mag)


class ChannelAdaptiveFusion(nn.Module):
    """Channel-wise adaptive gated fusion block (proj_dim=128)."""

    def __init__(self, spatial_dim: int = 1280, freq_dim: int = 128, proj_dim: int = 128):
        super().__init__()
        self.proj_s = nn.Linear(spatial_dim, proj_dim)
        self.proj_f = nn.Linear(freq_dim, proj_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, z_s: torch.Tensor, z_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e_s = self.proj_s(z_s)
        e_f = self.proj_f(z_f)
        alpha = self.gate_net(torch.cat([e_s, e_f], dim=1))
        fused = self.norm(alpha * e_s + (1.0 - alpha) * e_f)
        return fused, alpha


class DualDomainQualityGate(nn.Module):
    """Dual-Domain Motion Quality Gate (EfficientNet-B0 + 2D FFT stream)."""

    def __init__(self, num_ordinal_classes: int = 3):
        super().__init__()
        self.num_classes = num_ordinal_classes
        self.spatial = models.efficientnet_b0(weights=None)
        orig_conv = self.spatial.features[0][0]
        self.spatial.features[0][0] = nn.Conv2d(
            1,
            orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=False,
        )
        in_feat = self.spatial.classifier[1].in_features
        self.spatial.classifier = nn.Identity()

        self.frequency = GatedFrequencyStream(out_dim=128)
        self.fusion = ChannelAdaptiveFusion(spatial_dim=in_feat, freq_dim=128, proj_dim=128)
        self.ordinal_head = nn.Linear(128, num_ordinal_classes - 1)
        self.quality_head = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, img_spatial: torch.Tensor, kspace_mag: torch.Tensor) -> Dict[str, torch.Tensor]:
        feat_s = self.spatial(img_spatial)
        feat_f = self.frequency(kspace_mag)
        fused, alpha = self.fusion(feat_s, feat_f)
        return {
            "ordinal_logits": self.ordinal_head(fused),
            "quality_score": self.quality_head(fused).squeeze(-1),
            "embedding": fused,
            "alpha_gate": alpha,
        }
