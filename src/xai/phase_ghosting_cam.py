"""Phase Ghosting Explainability and Grad-CAM Attribution Module.

Provides gradient-weighted class activation mapping (Grad-CAM) over spatial
feature representations and frequency-domain phase-encoding anomaly maps to
explain scanner quality gate verdicts to MRI technologists and radiologists.
"""

import threading
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhaseGhostingCAM:
    """Computes Grad-CAM spatial heatmaps and frequency attribution maps."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        """Initializes the CAM explainer.

        Args:
            model: DualDomainMotionGate or SpatialBackbone model instance.
            target_layer: Target convolutional layer for feature maps.
                If None, automatically discovers the last conv layer of the spatial stream.
        """
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or self._find_target_layer()

        self._lock = threading.Lock()
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._hooks = []
        self._register_hooks()

    def _find_target_layer(self) -> nn.Module:
        """Discovers the final feature-stage convolutional layer of the spatial stream."""
        # Check for spatial_backbone, spatial_stream, or spatial
        root = getattr(
            self.model,
            "spatial_backbone",
            getattr(self.model, "spatial_stream", getattr(self.model, "spatial", self.model)),
        )

        # If root is SpatialBackbone wrapper, look inside
        if hasattr(root, "backbone"):
            root = root.backbone

        if hasattr(root, "features"):
            return root.features[-1]

        # If root is Sequential
        if isinstance(root, nn.Sequential):
            # Check for EfficientNet-B0 or ConvNeXt where first module is features
            if hasattr(root[0], "features"):
                return root[0].features[-1]
            if isinstance(root[0], nn.Sequential): # e.g. base.features in Sequential(base.features, pool)
                return root[0][-1]
            # Check for ResNet where module [7] is layer4
            for mod in reversed(list(root)):
                if isinstance(mod, nn.Sequential) and len(mod) > 0 and not isinstance(mod, nn.AdaptiveAvgPool2d):
                    return mod[-1]

        # Generic reverse search for last Conv2d or container with Conv2d
        candidates = []
        for module in root.modules():
            if isinstance(module, nn.Conv2d):
                candidates.append(module)
        if candidates:
            return candidates[-1]

        raise ValueError("Could not automatically locate a target layer for Grad-CAM.")

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

        h1 = self.target_layer.register_forward_hook(forward_hook)
        h2 = self.target_layer.register_full_backward_hook(backward_hook)
        self._hooks.extend([h1, h2])

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def generate_cam(
        self,
        image_tensor: torch.Tensor,
        kspace_tensor: Optional[torch.Tensor] = None,
        target_ordinal_index: int = 1,
    ) -> np.ndarray:
        """Generates spatial Grad-CAM activation heatmap for a single slice.

        Args:
            image_tensor: Normalized spatial slice [1, 1, H, W] or [1, C, H, W].
            kspace_tensor: Normalized FFT log-magnitude [1, 1, H, W].
            target_ordinal_index: Ordinal threshold index to differentiate (default: 1).

        Returns:
            Normalized 2D heatmap [H, W] in range [0.0, 1.0].
        """
        with self._lock:
            self.model.zero_grad(set_to_none=True)
            device = next(self.model.parameters()).device
            img_dev = image_tensor.to(device)

            is_dual_model = hasattr(self.model, "freq_stream") or hasattr(self.model, "frequency")
            if kspace_tensor is not None and is_dual_model:
                ksp_dev = kspace_tensor.to(device)
                out = self.model(img_dev, ksp_dev)
            elif is_dual_model and kspace_tensor is None:
                # Generate dummy kspace if not provided but required by dual domain
                ksp_dev = torch.zeros_like(img_dev)
                out = self.model(img_dev, ksp_dev)
            else:
                out = self.model(img_dev)

            logits = out["ordinal_logits"]
            target_score = logits[0, target_ordinal_index]

            target_score.backward(retain_graph=False)

            if self.gradients is None or self.activations is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

            # Pool gradients across spatial dimensions (global average pooling)
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
            cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # [1, 1, H', W']

            # Positive evidence attribution (standard Grad-CAM) with absolute fallback
            cam_pos = F.relu(cam)
            if cam_pos.max() > 1e-6:
                cam = cam_pos
            else:
                cam = torch.abs(cam)

            # Upsample to input resolution
            _, _, H, W = image_tensor.shape
            cam_upsampled = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
            cam_arr = cam_upsampled.squeeze().detach().cpu().numpy()

            # Clean up hook buffers and gradients immediately to release graph nodes and memory
            self.activations = None
            self.gradients = None
            self.model.zero_grad(set_to_none=True)

            # Normalize to [0.0, 1.0]
            max_val = np.max(cam_arr)
            min_val = np.min(cam_arr)
            if max_val - min_val > 1e-8:
                cam_arr = (cam_arr - min_val) / (max_val - min_val)
            else:
                cam_arr = np.zeros_like(cam_arr)

            return cam_arr

    @staticmethod
    def compute_frequency_profile(kspace_magnitude: np.ndarray) -> Dict[str, float]:
        """Calculates directional frequency metrics reflecting phase-encode ripple energy."""
        # Axis 0 (horizontal lines) vs Axis 1 (vertical lines)
        h_profile = np.mean(kspace_magnitude, axis=1)
        v_profile = np.mean(kspace_magnitude, axis=0)

        h_energy = float(np.std(h_profile))
        v_energy = float(np.std(v_profile))

        # Peak-to-mean ghosting metric
        h_papr = float(np.max(h_profile) / (np.mean(h_profile) + 1e-6))
        v_papr = float(np.max(v_profile) / (np.mean(v_profile) + 1e-6))

        detected_axis = "vertical" if v_papr > h_papr else "horizontal"

        return {
            "horizontal_dispersion": round(h_energy, 4),
            "vertical_dispersion": round(v_energy, 4),
            "dominant_ghosting_axis": detected_axis,
            "axis_anisotropy_ratio": round(max(v_papr, h_papr) / (min(v_papr, h_papr) + 1e-6), 3),
        }

    @staticmethod
    def synthesize_report(
        slice_idx: int,
        severity_label: int,
        quality_score: float,
        cam_map: np.ndarray,
        freq_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Synthesizes structured radiologist explainability finding."""
        # Find quadrant with maximum CAM activation
        H, W = cam_map.shape
        mid_y, mid_x = H // 2, W // 2
        q_scores = {
            "Anterior / Superior": np.mean(cam_map[:mid_y, :]),
            "Posterior / Inferior": np.mean(cam_map[mid_y:, :]),
            "Left Hemispheric": np.mean(cam_map[:, :mid_x]),
            "Right Hemispheric": np.mean(cam_map[:, mid_x:]),
        }
        dominant_quadrant = max(q_scores, key=q_scores.get)

        severity_names = {0: "Diagnostic (No Motion)", 1: "Moderate (Diagnostic with Caution)", 2: "Severe (Non-Diagnostic)"}
        actions = {0: "PASS", 1: "NOTIFY_OPERATOR", 2: "TRIGGER_RESCAN"}

        if severity_label == 0:
            finding = "Diagnostic scan. Pristine tissue-air boundary definitions and uniform k-space spectral decay."
        elif severity_label == 1:
            finding = (
                f"Moderate phase-encoding ghosting observed primarily in {dominant_quadrant} region. "
                f"Dominant artifact axis: {freq_profile['dominant_ghosting_axis']}. "
                "Minor edge blur present; clinical evaluation feasible with caution."
            )
        else:
            finding = (
                f"Severe non-diagnostic motion corruption. High-energy phase disruption along "
                f"{freq_profile['dominant_ghosting_axis']} axis. Severe anatomical distortion in {dominant_quadrant}. "
                "Immediate sequence re-acquisition indicated."
            )

        return {
            "slice_index": slice_idx,
            "severity_class": severity_label,
            "severity_name": severity_names[severity_label],
            "quality_score": round(float(quality_score), 4),
            "recommended_action": actions[severity_label],
            "anatomical_focus": dominant_quadrant,
            "frequency_profile": freq_profile,
            "radiology_finding_text": finding,
        }
