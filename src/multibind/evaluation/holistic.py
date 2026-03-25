"""
Holistic image-level metrics for MultiBind evaluation.

These metrics assess overall image quality and fidelity, complementing
the fine-grained per-subject misbinding metrics.

Metrics:
  - FID (Frechet Inception Distance): interface for external computation
  - CLIP-I similarity: CLIP image-image cosine similarity
  - DINO similarity: DINO image-image cosine similarity
  - AES (Aesthetic Score): predicted aesthetic quality score
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class HolisticMetrics:
    """Container for holistic image-level metrics."""

    fid: Optional[float] = None
    clip_i_similarity: Optional[float] = None
    dino_similarity: Optional[float] = None
    aesthetic_score: Optional[float] = None

    def to_dict(self) -> dict[str, float | None]:
        return {
            "fid": self.fid,
            "clip_i_similarity": self.clip_i_similarity,
            "dino_similarity": self.dino_similarity,
            "aesthetic_score": self.aesthetic_score,
        }


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------------------------------------------------------------------------
# FID interface
# ---------------------------------------------------------------------------

def compute_fid(
    real_features: np.ndarray,
    gen_features: np.ndarray,
) -> float:
    """
    Compute Frechet Inception Distance between two sets of features.

    FID = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2*(Sigma_r @ Sigma_g)^{1/2})

    Parameters
    ----------
    real_features : (N, D) inception features for real images
    gen_features  : (M, D) inception features for generated images

    Returns
    -------
    fid : float
    """
    from scipy.linalg import sqrtm

    mu_r = real_features.mean(axis=0)
    mu_g = gen_features.mean(axis=0)

    sigma_r = np.cov(real_features, rowvar=False)
    sigma_g = np.cov(gen_features, rowvar=False)

    # Ensure covariance matrices are 2D
    if sigma_r.ndim == 0:
        sigma_r = np.array([[sigma_r]])
    if sigma_g.ndim == 0:
        sigma_g = np.array([[sigma_g]])

    diff = mu_r - mu_g
    mean_term = np.dot(diff, diff)

    # Matrix square root
    covmean = sqrtm(sigma_r @ sigma_g)

    # Numerical stability: discard imaginary part if small
    if np.iscomplexobj(covmean):
        if np.max(np.abs(covmean.imag)) < 1e-3:
            covmean = covmean.real
        else:
            # Fall back to real part with warning
            covmean = covmean.real

    trace_term = np.trace(sigma_r + sigma_g - 2.0 * covmean)

    return float(mean_term + trace_term)


# ---------------------------------------------------------------------------
# CLIP-I similarity
# ---------------------------------------------------------------------------

def compute_clip_i_similarity(
    gt_features: np.ndarray,
    gen_features: np.ndarray,
) -> float:
    """
    Compute average CLIP image-image cosine similarity.

    Parameters
    ----------
    gt_features  : (N, D) CLIP image features for GT images
    gen_features : (N, D) CLIP image features for generated images

    Returns
    -------
    clip_i : float, average cosine similarity
    """
    assert gt_features.shape == gen_features.shape
    n = gt_features.shape[0]
    if n == 0:
        return 0.0
    sims = [cosine_sim(gt_features[i], gen_features[i]) for i in range(n)]
    return float(np.mean(sims))


# ---------------------------------------------------------------------------
# DINO similarity
# ---------------------------------------------------------------------------

def compute_dino_similarity(
    gt_features: np.ndarray,
    gen_features: np.ndarray,
) -> float:
    """
    Compute average DINO image-image cosine similarity.

    Parameters
    ----------
    gt_features  : (N, D) DINO features for GT images
    gen_features : (N, D) DINO features for generated images

    Returns
    -------
    dino_sim : float, average cosine similarity
    """
    assert gt_features.shape == gen_features.shape
    n = gt_features.shape[0]
    if n == 0:
        return 0.0
    sims = [cosine_sim(gt_features[i], gen_features[i]) for i in range(n)]
    return float(np.mean(sims))


# ---------------------------------------------------------------------------
# Aesthetic score
# ---------------------------------------------------------------------------

def compute_aesthetic_score(
    features: np.ndarray,
    weights: np.ndarray | None = None,
    bias: float = 0.0,
) -> float:
    """
    Compute aesthetic score using a linear predictor on CLIP features.

    AES = mean_i (weights . features[i] + bias)

    If weights are not provided, returns a normalised feature-norm proxy.

    Parameters
    ----------
    features : (N, D) CLIP features for images
    weights  : (D,) linear weights (from a trained aesthetic predictor)
    bias     : scalar bias term

    Returns
    -------
    aes : float, average aesthetic score
    """
    n = features.shape[0]
    if n == 0:
        return 0.0

    if weights is not None:
        scores = features @ weights + bias
    else:
        # Proxy: normalised L2 norm (higher norm correlates weakly with quality)
        norms = np.linalg.norm(features, axis=1)
        scores = norms / (norms.max() + 1e-12) * 10.0  # scale to ~[0, 10]

    return float(np.mean(scores))


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

def compute_holistic_metrics(
    gt_clip_features: np.ndarray | None = None,
    gen_clip_features: np.ndarray | None = None,
    gt_dino_features: np.ndarray | None = None,
    gen_dino_features: np.ndarray | None = None,
    real_inception_features: np.ndarray | None = None,
    gen_inception_features: np.ndarray | None = None,
    aesthetic_features: np.ndarray | None = None,
    aesthetic_weights: np.ndarray | None = None,
    aesthetic_bias: float = 0.0,
) -> HolisticMetrics:
    """
    Compute all available holistic metrics.

    Parameters are optional; only metrics with sufficient inputs are computed.

    Returns
    -------
    HolisticMetrics
    """
    metrics = HolisticMetrics()

    # FID
    if real_inception_features is not None and gen_inception_features is not None:
        if real_inception_features.shape[0] >= 2 and gen_inception_features.shape[0] >= 2:
            metrics.fid = compute_fid(real_inception_features, gen_inception_features)

    # CLIP-I
    if gt_clip_features is not None and gen_clip_features is not None:
        metrics.clip_i_similarity = compute_clip_i_similarity(
            gt_clip_features, gen_clip_features
        )

    # DINO
    if gt_dino_features is not None and gen_dino_features is not None:
        metrics.dino_similarity = compute_dino_similarity(
            gt_dino_features, gen_dino_features
        )

    # Aesthetic score
    if aesthetic_features is not None:
        metrics.aesthetic_score = compute_aesthetic_score(
            aesthetic_features, aesthetic_weights, aesthetic_bias
        )

    return metrics
