"""
JS divergence shift metric for MultiBind evaluation.

Measures how much the row-wise similarity distributions shift between
GT and generated images.

Eq 15: Row-wise softmax distributions
  q_x(i, j) = exp(S_x[i,j]) / sum_k exp(S_x[i,k])

Eq 16: Average JS divergence
  JS_shift = (1 / |I|) * sum_i JS( q_gt(i, :) || q_gen(i, :) )

where JS is the Jensen-Shannon divergence:
  JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M),  M = 0.5*(P+Q)
"""

from __future__ import annotations

import numpy as np
from scipy.special import rel_entr


def row_softmax(S: np.ndarray) -> np.ndarray:
    """
    Compute row-wise softmax of a similarity matrix (Eq 15).

    q(i, j) = exp(S[i,j]) / sum_k exp(S[i,k])

    Parameters
    ----------
    S : (N, M) similarity matrix

    Returns
    -------
    q : (N, M) row-wise probability distributions
    """
    S = np.asarray(S, dtype=np.float64)
    # Numerical stability: subtract row max
    row_max = S.max(axis=1, keepdims=True)
    exp_S = np.exp(S - row_max)
    row_sum = exp_S.sum(axis=1, keepdims=True)
    # Avoid division by zero
    row_sum = np.maximum(row_sum, 1e-30)
    return exp_S / row_sum


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute KL(P || Q) for 1-D probability distributions.

    Uses scipy.special.rel_entr for numerical stability.
    KL(P || Q) = sum_i p_i * log(p_i / q_i)

    Parameters
    ----------
    p, q : 1-D arrays (probability distributions, must sum to ~1)

    Returns
    -------
    kl : float, KL divergence (non-negative)
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    # Clip to avoid log(0) issues
    p = np.clip(p, 1e-30, None)
    q = np.clip(q, 1e-30, None)
    return float(np.sum(rel_entr(p, q)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute Jensen-Shannon divergence between two distributions.

    JS(P || Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    where M = 0.5 * (P + Q)

    Parameters
    ----------
    p, q : 1-D probability distributions

    Returns
    -------
    js : float in [0, log(2)] (using natural log)
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)


def js_divergence_per_row(
    S_gt: np.ndarray,
    S_gen: np.ndarray,
) -> np.ndarray:
    """
    Compute per-row JS divergence between softmax distributions of S_gt and S_gen.

    Parameters
    ----------
    S_gt  : (N, N) GT similarity matrix
    S_gen : (N, N) Gen-to-GT similarity matrix

    Returns
    -------
    js_per_row : (N,) JS divergence for each subject (row)
    """
    q_gt = row_softmax(S_gt)
    q_gen = row_softmax(S_gen)

    n = S_gt.shape[0]
    js_vals = np.zeros(n, dtype=np.float64)
    for i in range(n):
        js_vals[i] = js_divergence(q_gt[i], q_gen[i])
    return js_vals


def js_divergence_shift(
    S_gt: np.ndarray,
    S_gen: np.ndarray,
) -> float:
    """
    Compute the average JS divergence shift (Eq 16).

    JS_shift = (1 / |I|) * sum_i JS( q_gt(i,:) || q_gen(i,:) )

    Parameters
    ----------
    S_gt  : (N, N) GT similarity matrix
    S_gen : (N, N) Gen-to-GT similarity matrix

    Returns
    -------
    js_shift : float, average JS divergence across subjects
    """
    js_per_row = js_divergence_per_row(S_gt, S_gen)
    n = len(js_per_row)
    if n == 0:
        return 0.0
    return float(js_per_row.sum() / n)
