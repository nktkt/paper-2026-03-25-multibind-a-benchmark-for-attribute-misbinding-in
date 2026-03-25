"""
Subject matching: assign generated subjects to ground-truth slots.

Uses IoU between bounding boxes (or masks) with a greedy or optimal
assignment to produce a 1-to-1 mapping gen_idx -> gt_idx.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from multibind.data.schema import BoundingBox, SubjectCrop


@dataclass
class MatchResult:
    """
    Result of matching generated subjects to GT slots.

    Attributes
    ----------
    gen_to_gt : dict[int, int]
        Mapping from generated subject index to ground-truth subject_id.
    iou_matrix : np.ndarray
        Full IoU matrix of shape (N_gen, N_gt).
    matched_ious : dict[int, float]
        IoU value for each matched pair (keyed by gen index).
    unmatched_gen : list[int]
        Generated subject indices that were not matched.
    unmatched_gt : list[int]
        GT subject_ids that have no matching generated subject.
    """

    gen_to_gt: dict[int, int] = field(default_factory=dict)
    iou_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    matched_ious: dict[int, float] = field(default_factory=dict)
    unmatched_gen: list[int] = field(default_factory=list)
    unmatched_gt: list[int] = field(default_factory=list)


def compute_iou_matrix(
    gen_bboxes: list[BoundingBox],
    gt_bboxes: list[BoundingBox],
) -> np.ndarray:
    """
    Compute the IoU matrix between generated and GT bounding boxes.

    Returns
    -------
    iou_matrix : np.ndarray of shape (N_gen, N_gt)
    """
    n_gen = len(gen_bboxes)
    n_gt = len(gt_bboxes)
    iou_mat = np.zeros((n_gen, n_gt), dtype=np.float64)
    for i in range(n_gen):
        for j in range(n_gt):
            iou_mat[i, j] = gen_bboxes[i].iou(gt_bboxes[j])
    return iou_mat


def compute_mask_iou_matrix(
    gen_masks: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> np.ndarray:
    """
    Compute IoU between pairs of binary masks.

    Parameters
    ----------
    gen_masks : list of binary masks, each shape (H, W)
    gt_masks  : list of binary masks, each shape (H, W)

    Returns
    -------
    iou_matrix : np.ndarray of shape (N_gen, N_gt)
    """
    n_gen = len(gen_masks)
    n_gt = len(gt_masks)
    iou_mat = np.zeros((n_gen, n_gt), dtype=np.float64)
    for i in range(n_gen):
        for j in range(n_gt):
            g = gen_masks[i].astype(bool)
            t = gt_masks[j].astype(bool)
            inter = np.logical_and(g, t).sum()
            union = np.logical_or(g, t).sum()
            iou_mat[i, j] = inter / union if union > 0 else 0.0
    return iou_mat


def match_subjects(
    gen_subjects: list[SubjectCrop],
    gt_subjects: list[SubjectCrop],
    iou_threshold: float = 0.3,
    use_masks: bool = False,
    gen_masks: list[np.ndarray] | None = None,
    gt_masks: list[np.ndarray] | None = None,
) -> MatchResult:
    """
    Match generated subjects to GT slots using Hungarian algorithm on IoU.

    Parameters
    ----------
    gen_subjects : list[SubjectCrop]
        Subjects detected in the generated image.
    gt_subjects : list[SubjectCrop]
        Ground-truth subjects.
    iou_threshold : float
        Minimum IoU for a valid match.
    use_masks : bool
        If True and masks are provided, use mask IoU instead of bbox IoU.
    gen_masks, gt_masks : optional mask arrays for mask-based IoU.

    Returns
    -------
    MatchResult
    """
    if use_masks and gen_masks is not None and gt_masks is not None:
        iou_mat = compute_mask_iou_matrix(gen_masks, gt_masks)
    else:
        gen_bboxes = [s.bbox for s in gen_subjects]
        gt_bboxes = [s.bbox for s in gt_subjects]
        iou_mat = compute_iou_matrix(gen_bboxes, gt_bboxes)

    n_gen, n_gt = iou_mat.shape

    if n_gen == 0 or n_gt == 0:
        return MatchResult(
            iou_matrix=iou_mat,
            unmatched_gen=list(range(n_gen)),
            unmatched_gt=[s.subject_id for s in gt_subjects],
        )

    # Hungarian assignment on negative IoU (we want to maximise)
    cost = -iou_mat
    row_ind, col_ind = linear_sum_assignment(cost)

    gen_to_gt: dict[int, int] = {}
    matched_ious: dict[int, float] = {}
    matched_gen = set()
    matched_gt = set()

    for r, c in zip(row_ind, col_ind):
        if iou_mat[r, c] >= iou_threshold:
            gen_to_gt[r] = gt_subjects[c].subject_id
            matched_ious[r] = float(iou_mat[r, c])
            matched_gen.add(r)
            matched_gt.add(gt_subjects[c].subject_id)

    unmatched_gen = [i for i in range(n_gen) if i not in matched_gen]
    unmatched_gt = [s.subject_id for s in gt_subjects if s.subject_id not in matched_gt]

    return MatchResult(
        gen_to_gt=gen_to_gt,
        iou_matrix=iou_mat,
        matched_ious=matched_ious,
        unmatched_gen=unmatched_gen,
        unmatched_gt=unmatched_gt,
    )
