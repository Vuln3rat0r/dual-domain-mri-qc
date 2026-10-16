from __future__ import annotations
"""Evaluation Metrics and Loss Functions for Ordinal Motion Quality Gating.

Implements Cumulative Link Ordinal Loss, Quadratic Weighted Kappa (QWK),
and Volumetric Sequence Triage logic.
"""

from typing import Dict, Any, List
import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except (ImportError, ModuleNotFoundError, AttributeError):
    _HAS_TORCH = False
    class _MockModule:
        pass
    nn = type("nn", (), {"Module": _MockModule})
    F = None

from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score


class CumulativeLinkLoss(nn.Module):
    """Ordinal loss evaluating cumulative binary logit cross-entropy."""

    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.num_cuts = num_classes - 1

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Evaluate cumulative cross-entropy.

        Args:
            logits: (B, num_cuts) raw unbounded cumulative logits.
            targets: (B,) integer labels in {0, ..., num_classes - 1}.
        """
        B = logits.shape[0]
        loss = torch.tensor(0.0, device=logits.device)
        
        for k in range(self.num_cuts):
            binary_target = (targets > k).float()
            loss = loss + F.binary_cross_entropy_with_logits(logits[:, k], binary_target)
            
        return loss / self.num_cuts


def logits_to_ordinal_preds(
    logits: np.ndarray,
    threshold: float | tuple[float, float] | np.ndarray = 0.5,
    mode: str | None = None
) -> np.ndarray:
    """Convert cumulative logits to discrete ordinal classes {0, 1, 2}.

    Args:
        logits: (N, num_cuts) float array.
        threshold: scalar cutoff or tuple (tau_0, tau_1) for ordinal cuts.
        mode: optional operating mode preset:
              - 'balanced' (default): tau = (0.50, 0.50)
              - 'high_sensitivity_neuro': tau = (0.30, 0.10)
    """
    if mode == "high_sensitivity_neuro":
        tau_0, tau_1 = 0.30, 0.10
    elif mode == "balanced" or mode is None:
        if isinstance(threshold, (tuple, list, np.ndarray)) and len(threshold) == 2:
            tau_0, tau_1 = float(threshold[0]), float(threshold[1])
        else:
            tau_0 = tau_1 = float(threshold)
    else:
        raise ValueError(f"Unknown operating mode: {mode}. Choose 'balanced' or 'high_sensitivity_neuro'.")

    logits_clipped = np.clip(logits, -50.0, 50.0)
    probs = 1.0 / (1.0 + np.exp(-logits_clipped))
    
    p_any = probs[:, 0] >= tau_0
    p_sev = probs[:, 1] >= tau_1
    return (p_any.astype(int) + (p_any & p_sev).astype(int))


def evaluate_ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Quadratic Weighted Kappa and Balanced Accuracy."""
    qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    exact_acc = np.mean(y_true == y_pred)
    
    return {
        "qwk": float(qwk),
        "balanced_acc": float(bal_acc),
        "exact_acc": float(exact_acc)
    }


def bootstrap_qwk_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = 42
) -> Dict[str, float]:
    """Evaluate 95% bootstrap confidence interval for Quadratic Weighted Kappa."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    qwk_samples = []
    
    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, size=n)
        sample_true = y_true[indices]
        sample_pred = y_pred[indices]
        # Skip degenerate samples with only 1 class
        if len(np.unique(sample_true)) < 2:
            continue
        val = cohen_kappa_score(sample_true, sample_pred, weights="quadratic")
        qwk_samples.append(val)
        
    qwk_samples = np.array(qwk_samples)
    ci_lower = float(np.percentile(qwk_samples, 100 * (alpha / 2)))
    ci_upper = float(np.percentile(qwk_samples, 100 * (1 - alpha / 2)))
    mean_qwk = float(np.mean(qwk_samples))
    
    return {
        "qwk_mean": mean_qwk,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper
    }


def volumetric_sequence_triage(
    slice_quality_scores: List[float],
    quality_threshold: float = 0.50,
    max_corrupted_ratio: float = 0.20,
    max_consecutive_run: int = 4
) -> Dict[str, Any]:
    """Evaluate pulse sequence triage action from slice-level quality scores."""
    scores = np.array(slice_quality_scores, dtype=np.float32)
    M = len(scores)
    if M == 0:
        return {"action": "REJECT", "mean_q": 0.0, "corrupted_fraction": 1.0}

    mean_q = float(np.mean(scores))
    corrupted_flags = (scores < quality_threshold).astype(int)
    corrupted_fraction = float(np.mean(corrupted_flags))

    # Evaluate worst consecutive non-diagnostic run length
    max_run = 0
    cur_run = 0
    for flag in corrupted_flags:
        if flag == 1:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0

    if corrupted_fraction < 0.10 and mean_q >= 0.80 and max_run < 3:
        action = "ACCEPT"
        recommendation = "Diagnostic scan verified. Forward to PACS archive."
    elif corrupted_fraction < max_corrupted_ratio and max_run < max_consecutive_run:
        action = "CAUTION"
        recommendation = "Marginal motion detected. Flag scan for radiologist review."
    else:
        action = "REPEAT"
        recommendation = "Non-diagnostic motion artifact. Repeat sequence with motion-reduction trajectory."

    return {
        "action": action,
        "mean_quality": round(mean_q, 4),
        "corrupted_fraction": round(corrupted_fraction, 4),
        "worst_run_length": int(max_run),
        "recommendation": recommendation
    }
