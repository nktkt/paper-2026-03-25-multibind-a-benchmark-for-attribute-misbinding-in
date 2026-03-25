"""
Binary indicators for MultiBind evaluation.

Binarises the delta matrix into per-cell, per-subject, and per-image indicators.

Per-cell indicators (Eq 3-4):
  Cons[i,j] = 1  if j==i AND Delta[i,i] >= thresh_cons
  Conf[i,j] = 1  if j!=i AND Delta[i,j] >= thresh_conf

Subject-level outcomes (Eq 5-8):
  Confused_i     = OR_{j!=i} Conf[i,j]                   (Eq 5)
  Inconsistent_i = NOT Cons[i,i]                          (Eq 6)
  Success_i      = Cons[i,i] AND NOT Confused_i           (Eq 7)
  Drift_i        = Inconsistent_i AND NOT Confused_i      (Eq 8)

Image-level patterns (Eq 9-14):
  M[i,j] = Cons[i,j] OR Conf[i,j]                        (Eq 9)
  r_i = sum_j M[i,j]                (row degree)          (Eq 10)
  c_j = sum_i M[i,j]                (col degree)          (Eq 11)
  n_conf = sum_{i!=j} Conf[i,j]     (total off-diag conf)

  Swap      = n_conf>0 AND max(r_i)<=1 AND max(c_j)<=1   (Eq 12)
  Dominance = exists unique j s.t. c_j == |I|             (Eq 13)
  Blending  = max(r_i) >= 2                               (Eq 14)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class SubjectOutcome(str, Enum):
    """Possible outcomes for a single subject."""
    SUCCESS = "success"
    CONFUSED = "confused"
    INCONSISTENT = "inconsistent"
    DRIFT = "drift"


class ImagePattern(str, Enum):
    """Possible misbinding patterns at the image level."""
    PERFECT = "perfect"     # all subjects successful
    SWAP = "swap"           # clean attribute swap
    DOMINANCE = "dominance" # one GT dominates all generated
    BLENDING = "blending"   # attributes merged across subjects
    OTHER = "other"         # none of the above


@dataclass
class BinaryIndicatorResult:
    """Full result of binary indicator computation for one dimension."""

    # Per-cell indicators (N x N)
    cons: np.ndarray  # Consistency matrix
    conf: np.ndarray  # Confusion matrix

    # Subject-level outcomes
    subject_outcomes: list[SubjectOutcome]
    success: np.ndarray     # (N,) boolean
    confused: np.ndarray    # (N,) boolean
    inconsistent: np.ndarray  # (N,) boolean
    drift: np.ndarray       # (N,) boolean

    # Image-level pattern
    image_pattern: ImagePattern

    # Auxiliary
    M: np.ndarray  # Combined assignment matrix (N x N)
    row_degrees: np.ndarray  # (N,)
    col_degrees: np.ndarray  # (N,)
    n_conf: int              # total off-diagonal confusion count

    dimension: str = ""


def compute_cons(
    delta: np.ndarray,
    thresh_cons: float = 0.0,
) -> np.ndarray:
    """
    Compute the consistency indicator matrix (Eq 3).

    Cons[i,j] = 1  if j==i AND Delta[i,i] >= thresh_cons
    Cons[i,j] = 0  otherwise

    Parameters
    ----------
    delta : (N, N) baseline-corrected delta matrix
    thresh_cons : threshold for diagonal consistency

    Returns
    -------
    cons : (N, N) binary matrix
    """
    n = delta.shape[0]
    cons = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        if delta[i, i] >= thresh_cons:
            cons[i, i] = 1
    return cons


def compute_conf(
    delta: np.ndarray,
    thresh_conf: float = 0.0,
) -> np.ndarray:
    """
    Compute the confusion indicator matrix (Eq 4).

    Conf[i,j] = 1  if j!=i AND Delta[i,j] >= thresh_conf
    Conf[i,j] = 0  otherwise (including diagonal)

    Parameters
    ----------
    delta : (N, N) baseline-corrected delta matrix
    thresh_conf : threshold for off-diagonal confusion

    Returns
    -------
    conf : (N, N) binary matrix (diagonal always 0)
    """
    n = delta.shape[0]
    conf = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(n):
            if i != j and delta[i, j] >= thresh_conf:
                conf[i, j] = 1
    return conf


def compute_subject_outcomes(
    cons: np.ndarray,
    conf: np.ndarray,
) -> tuple[list[SubjectOutcome], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute subject-level outcomes (Eq 5-8).

    Parameters
    ----------
    cons : (N, N) consistency indicator matrix
    conf : (N, N) confusion indicator matrix

    Returns
    -------
    outcomes : list of SubjectOutcome for each subject
    success : (N,) boolean array
    confused : (N,) boolean array
    inconsistent : (N,) boolean array
    drift : (N,) boolean array
    """
    n = cons.shape[0]

    # Eq 5: Confused_i = OR_{j!=i} Conf[i,j]
    confused = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and conf[i, j] == 1:
                confused[i] = True
                break

    # Eq 6: Inconsistent_i = NOT Cons[i,i]
    inconsistent = np.array([cons[i, i] == 0 for i in range(n)], dtype=bool)

    # Eq 7: Success_i = Cons[i,i] AND NOT Confused_i
    success = np.array([cons[i, i] == 1 and not confused[i] for i in range(n)], dtype=bool)

    # Eq 8: Drift_i = Inconsistent_i AND NOT Confused_i
    drift = np.array([inconsistent[i] and not confused[i] for i in range(n)], dtype=bool)

    # Determine per-subject outcome label
    outcomes: list[SubjectOutcome] = []
    for i in range(n):
        if success[i]:
            outcomes.append(SubjectOutcome.SUCCESS)
        elif confused[i] and not inconsistent[i]:
            # Confused but consistent on diagonal
            outcomes.append(SubjectOutcome.CONFUSED)
        elif confused[i] and inconsistent[i]:
            # Both confused and inconsistent
            outcomes.append(SubjectOutcome.CONFUSED)
        elif drift[i]:
            outcomes.append(SubjectOutcome.DRIFT)
        else:
            # Inconsistent but not drift (shouldn't happen given definitions,
            # but handle gracefully)
            outcomes.append(SubjectOutcome.INCONSISTENT)

    return outcomes, success, confused, inconsistent, drift


def compute_image_patterns(
    cons: np.ndarray,
    conf: np.ndarray,
) -> tuple[ImagePattern, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Compute image-level misbinding pattern (Eq 9-14).

    Parameters
    ----------
    cons : (N, N) consistency indicator matrix
    conf : (N, N) confusion indicator matrix

    Returns
    -------
    pattern : ImagePattern
    M : (N, N) combined assignment matrix
    row_degrees : (N,) row degree vector
    col_degrees : (N,) col degree vector
    n_conf : total off-diagonal confusion count
    """
    n = cons.shape[0]

    # Eq 9: M[i,j] = Cons[i,j] OR Conf[i,j]
    M = np.logical_or(cons, conf).astype(np.int32)

    # Eq 10: r_i = sum_j M[i,j]
    row_degrees = M.sum(axis=1)

    # Eq 11: c_j = sum_i M[i,j]
    col_degrees = M.sum(axis=0)

    # n_conf = sum of off-diagonal Conf entries
    n_conf = 0
    for i in range(n):
        for j in range(n):
            if i != j:
                n_conf += int(conf[i, j])

    # Check for Perfect (all subjects successful = all diagonal cons, no conf)
    all_cons = all(cons[i, i] == 1 for i in range(n))
    if all_cons and n_conf == 0:
        return ImagePattern.PERFECT, M, row_degrees, col_degrees, n_conf

    # Eq 12: Swap = n_conf>0 AND max(r_i)<=1 AND max(c_j)<=1
    max_r = int(row_degrees.max()) if n > 0 else 0
    max_c = int(col_degrees.max()) if n > 0 else 0

    if n_conf > 0 and max_r <= 1 and max_c <= 1:
        return ImagePattern.SWAP, M, row_degrees, col_degrees, n_conf

    # Eq 13: Dominance = exists unique j s.t. c_j == |I|
    # |I| is the number of subjects (rows)
    dominant_cols = [j for j in range(n) if col_degrees[j] == n]
    if len(dominant_cols) == 1:
        return ImagePattern.DOMINANCE, M, row_degrees, col_degrees, n_conf

    # Eq 14: Blending = max(r_i) >= 2
    if max_r >= 2:
        return ImagePattern.BLENDING, M, row_degrees, col_degrees, n_conf

    return ImagePattern.OTHER, M, row_degrees, col_degrees, n_conf


def compute_all_binary_indicators(
    delta: np.ndarray,
    thresh_cons: float = 0.0,
    thresh_conf: float = 0.0,
    dimension: str = "",
) -> BinaryIndicatorResult:
    """
    Full binary indicator pipeline for one dimension.

    Computes Cons, Conf, subject outcomes, and image patterns from
    the delta matrix.

    Parameters
    ----------
    delta : (N, N) baseline-corrected delta matrix
    thresh_cons : threshold for Cons indicator
    thresh_conf : threshold for Conf indicator
    dimension : name of the attribute dimension

    Returns
    -------
    BinaryIndicatorResult
    """
    cons = compute_cons(delta, thresh_cons)
    conf = compute_conf(delta, thresh_conf)

    outcomes, success, confused, inconsistent, drift = compute_subject_outcomes(cons, conf)
    pattern, M, row_degrees, col_degrees, n_conf = compute_image_patterns(cons, conf)

    return BinaryIndicatorResult(
        cons=cons,
        conf=conf,
        subject_outcomes=outcomes,
        success=success,
        confused=confused,
        inconsistent=inconsistent,
        drift=drift,
        image_pattern=pattern,
        M=M,
        row_degrees=row_degrees,
        col_degrees=col_degrees,
        n_conf=n_conf,
        dimension=dimension,
    )
