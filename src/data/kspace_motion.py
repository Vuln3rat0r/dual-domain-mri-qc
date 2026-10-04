"""Physics-Grounded k-Space Motion Artifact Simulator.

In MRI, subject motion introduces linear and non-linear phase modulations
across phase-encoding trajectories in spatial frequency space (k-space),
producing phase-encoding ghosting and edge ringing upon inverse Fourier transform.
"""

import math
from typing import Tuple, Optional
import numpy as np


def compute_ghosting_ratio(slice_2d: np.ndarray, threshold_ratio: float = 0.10) -> float:
    """Compute Ghost-to-Signal Ratio (QI1) in background air.
    
    Extracts non-brain air background voxels and evaluates mean background ghost
    intensity relative to mean tissue signal intensity.
    """
    p95 = np.percentile(slice_2d, 95)
    tissue_mask = slice_2d > (p95 * threshold_ratio)
    air_mask = ~tissue_mask
    
    if not np.any(tissue_mask) or not np.any(air_mask):
        return 0.0
    
    mean_tissue = float(np.mean(slice_2d[tissue_mask]))
    mean_air = float(np.mean(slice_2d[air_mask]))
    return float(mean_air / (mean_tissue + 1e-7))


def compute_entropy_focus_criterion(slice_2d: np.ndarray) -> float:
    """Compute Entropy-Focus Criterion (EFC) measuring blur and ringing.
    
    Higher values indicate broader spatial dispersion and motion degradation.
    """
    max_val = float(np.max(slice_2d))
    if max_val < 1e-7:
        return 0.0
    norm_img = slice_2d / max_val
    pos_vals = norm_img[norm_img > 1e-7]
    efc = -np.sum(pos_vals * np.log(pos_vals))
    # Normalize by total number of pixels
    return float(efc / (slice_2d.size + 1e-7))


class KSpaceMotionTransform:
    """Simulates authentic phase-encoding motion artifacts in k-space."""

    def __init__(
        self,
        max_translation_pixels: float = 8.0,
        max_rotation_degrees: float = 4.0,
        motion_probability_per_line: float = 0.15,
        phase_encoding_axis: int = 1,
        random_seed: Optional[int] = None
    ):
        self.max_trans = max_translation_pixels
        self.max_rot = max_rotation_degrees
        self.prob = motion_probability_per_line
        self.axis = phase_encoding_axis
        self.rng = np.random.RandomState(random_seed)

    def __call__(self, slice_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Apply Fourier phase-shift jitter to a 2D MRI slice.

        Args:
            slice_2d: 2D float array in range [0, 1] representing clean MRI slice.

        Returns:
            Tuple of:
            - corrupted_slice: 2D float array in range [0, 1] with phase ghosting.
            - kspace_magnitude: Centered log-magnitude 2D spectrum.
            - motion_severity_score: Scalar severity index in [0, 1].
        """
        H, W = slice_2d.shape
        
        # 1. Forward 2D Fast Fourier Transform to k-space
        kspace = np.fft.fftshift(np.fft.fft2(slice_2d))
        
        # 2. Generate trajectory motion jitter along phase-encoding axis
        n_lines = H if self.axis == 0 else W
        corrupted_kspace = kspace.copy()

        # Random motion event points (e.g. abrupt patient head jerk)
        num_jerks = self.rng.randint(1, 4)
        jerk_lines = self.rng.choice(n_lines, size=num_jerks, replace=False)
        
        total_jitter_magnitude = 0.0
        for line_idx in jerk_lines:
            dx = self.rng.uniform(-self.max_trans, self.max_trans)
            dy = self.rng.uniform(-self.max_trans, self.max_trans)
            total_jitter_magnitude += math.sqrt(dx**2 + dy**2)
            
            # Apply phase-ramp modulation to corrupted phase lines
            band_width = self.rng.randint(4, 16)
            start_l = max(0, line_idx - band_width // 2)
            end_l = min(n_lines, line_idx + band_width // 2)

            kx = np.linspace(-np.pi, np.pi, W)
            ky = np.linspace(-np.pi, np.pi, H)
            grid_kx, grid_ky = np.meshgrid(kx, ky)

            phase_shift = np.exp(-1j * (grid_kx * dx + grid_ky * dy))
            if self.axis == 0:
                corrupted_kspace[start_l:end_l, :] *= phase_shift[start_l:end_l, :]
            else:
                corrupted_kspace[:, start_l:end_l] *= phase_shift[:, start_l:end_l]

        # 3. Inverse 2D FFT to reconstruct corrupted spatial slice
        reconstructed = np.fft.ifft2(np.fft.ifftshift(corrupted_kspace))
        corrupted_slice = np.abs(reconstructed)

        # Contrast re-normalization
        p1, p99 = np.percentile(corrupted_slice, (1, 99))
        corrupted_slice = np.clip((corrupted_slice - p1) / (p99 - p1 + 1e-7), 0.0, 1.0)

        # 4. Extract log-magnitude k-space spectrum for frequency stream
        log_kspace = np.log1p(np.abs(corrupted_kspace))
        log_kspace_norm = (log_kspace - np.min(log_kspace)) / (np.max(log_kspace) - np.min(log_kspace) + 1e-7)

        # Continuous severity metric normalized to [0, 1]
        severity_score = min(1.0, total_jitter_magnitude / (self.max_trans * 3.0))

        return corrupted_slice.astype(np.float32), log_kspace_norm.astype(np.float32), float(severity_score)

    @staticmethod
    def compute_fourier_magnitude(slice_2d: np.ndarray) -> np.ndarray:
        """Computes centered 2D FFT log-magnitude normalized to [0, 1]."""
        kspace = np.fft.fftshift(np.fft.fft2(slice_2d))
        log_kspace = np.log1p(np.abs(kspace))
        log_kspace_norm = (log_kspace - np.min(log_kspace)) / (np.max(log_kspace) - np.min(log_kspace) + 1e-7)
        return log_kspace_norm.astype(np.float32)

    def simulate_motion(self, slice_2d: np.ndarray, severity_level: int) -> Tuple[np.ndarray, np.ndarray, float]:
        """Apply targeted ordinal severity motion {0: Diagnostic/None, 1: Moderate, 2: Severe}.
        
        Args:
            slice_2d: 2D float array in [0, 1].
            severity_level: Integer in {0, 1, 2}.
            
        Returns:
            Tuple of (corrupted_slice, log_kspace_norm, severity_score).
        """
        if severity_level == 0:
            kspace = np.fft.fftshift(np.fft.fft2(slice_2d))
            log_kspace = np.log1p(np.abs(kspace))
            log_kspace_norm = (log_kspace - np.min(log_kspace)) / (np.max(log_kspace) - np.min(log_kspace) + 1e-7)
            return slice_2d.astype(np.float32), log_kspace_norm.astype(np.float32), 0.0
        
        H, W = slice_2d.shape
        kspace = np.fft.fftshift(np.fft.fft2(slice_2d))
        n_lines = H if self.axis == 0 else W
        corrupted_kspace = kspace.copy()

        if severity_level == 1:
            num_jerks = self.rng.randint(1, 3)
            trans_range = (2.0, 4.5)
        else: # severity_level == 2
            num_jerks = self.rng.randint(3, 6)
            trans_range = (6.0, 12.0)

        jerk_lines = self.rng.choice(n_lines, size=num_jerks, replace=False)
        total_jitter = 0.0

        for line_idx in jerk_lines:
            sign_x = self.rng.choice([-1.0, 1.0])
            sign_y = self.rng.choice([-1.0, 1.0])
            dx = sign_x * self.rng.uniform(trans_range[0], trans_range[1])
            dy = sign_y * self.rng.uniform(trans_range[0], trans_range[1])
            total_jitter += math.sqrt(dx**2 + dy**2)

            band_width = self.rng.randint(4, 14 if severity_level == 1 else 24)
            start_l = max(0, line_idx - band_width // 2)
            end_l = min(n_lines, line_idx + band_width // 2)

            kx = np.linspace(-np.pi, np.pi, W)
            ky = np.linspace(-np.pi, np.pi, H)
            grid_kx, grid_ky = np.meshgrid(kx, ky)

            phase_shift = np.exp(-1j * (grid_kx * dx + grid_ky * dy))
            if self.axis == 0:
                corrupted_kspace[start_l:end_l, :] *= phase_shift[start_l:end_l, :]
            else:
                corrupted_kspace[:, start_l:end_l] *= phase_shift[:, start_l:end_l]

        reconstructed = np.fft.ifft2(np.fft.ifftshift(corrupted_kspace))
        corrupted_slice = np.abs(reconstructed)

        p1, p99 = np.percentile(corrupted_slice, (1, 99))
        corrupted_slice = np.clip((corrupted_slice - p1) / (p99 - p1 + 1e-7), 0.0, 1.0)

        log_kspace = np.log1p(np.abs(corrupted_kspace))
        log_kspace_norm = (log_kspace - np.min(log_kspace)) / (np.max(log_kspace) - np.min(log_kspace) + 1e-7)

        score = min(1.0, total_jitter / 25.0)
        return corrupted_slice.astype(np.float32), log_kspace_norm.astype(np.float32), float(score)

