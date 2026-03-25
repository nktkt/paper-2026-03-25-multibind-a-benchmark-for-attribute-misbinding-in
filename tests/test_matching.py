"""Tests for subject matching."""

import pytest
import numpy as np

from multibind.data.schema import BoundingBox, SubjectCrop
from multibind.evaluation.matching import (
    compute_iou_matrix,
    compute_mask_iou_matrix,
    match_subjects,
)


def _make_subject(sid: int, x1: float, y1: float, x2: float, y2: float) -> SubjectCrop:
    return SubjectCrop(
        subject_id=sid,
        bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
    )


class TestIoUMatrix:
    def test_identical_boxes(self):
        bboxes = [
            BoundingBox(x1=0, y1=0, x2=100, y2=100),
            BoundingBox(x1=200, y1=0, x2=300, y2=100),
        ]
        iou_mat = compute_iou_matrix(bboxes, bboxes)
        assert iou_mat.shape == (2, 2)
        np.testing.assert_allclose(iou_mat[0, 0], 1.0)
        np.testing.assert_allclose(iou_mat[1, 1], 1.0)
        np.testing.assert_allclose(iou_mat[0, 1], 0.0)
        np.testing.assert_allclose(iou_mat[1, 0], 0.0)

    def test_partial_overlap(self):
        gen_bboxes = [BoundingBox(x1=0, y1=0, x2=100, y2=100)]
        gt_bboxes = [BoundingBox(x1=50, y1=50, x2=150, y2=150)]
        iou_mat = compute_iou_matrix(gen_bboxes, gt_bboxes)
        expected = 2500 / 17500
        np.testing.assert_allclose(iou_mat[0, 0], expected, rtol=1e-6)


class TestMaskIoU:
    def test_identical_masks(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 1
        iou_mat = compute_mask_iou_matrix([mask], [mask])
        np.testing.assert_allclose(iou_mat[0, 0], 1.0)

    def test_no_overlap_masks(self):
        m1 = np.zeros((100, 100), dtype=np.uint8)
        m1[0:30, 0:30] = 1
        m2 = np.zeros((100, 100), dtype=np.uint8)
        m2[60:90, 60:90] = 1
        iou_mat = compute_mask_iou_matrix([m1], [m2])
        np.testing.assert_allclose(iou_mat[0, 0], 0.0)

    def test_partial_overlap_masks(self):
        m1 = np.zeros((100, 100), dtype=np.uint8)
        m1[0:60, 0:60] = 1   # 3600 pixels
        m2 = np.zeros((100, 100), dtype=np.uint8)
        m2[30:90, 30:90] = 1  # 3600 pixels
        # Intersection: [30:60, 30:60] = 30*30 = 900
        # Union: 3600 + 3600 - 900 = 6300
        iou_mat = compute_mask_iou_matrix([m1], [m2])
        np.testing.assert_allclose(iou_mat[0, 0], 900.0 / 6300.0, rtol=1e-6)


class TestMatchSubjects:
    def test_perfect_match(self):
        """Generated subjects perfectly overlap GT."""
        gt = [
            _make_subject(0, 0, 0, 100, 100),
            _make_subject(1, 200, 0, 300, 100),
        ]
        gen = [
            _make_subject(0, 0, 0, 100, 100),
            _make_subject(1, 200, 0, 300, 100),
        ]
        result = match_subjects(gen, gt, iou_threshold=0.5)
        assert result.gen_to_gt == {0: 0, 1: 1}
        assert len(result.unmatched_gen) == 0
        assert len(result.unmatched_gt) == 0

    def test_swapped_match(self):
        """Generated subjects are swapped relative to GT."""
        gt = [
            _make_subject(0, 0, 0, 100, 100),
            _make_subject(1, 200, 0, 300, 100),
        ]
        gen = [
            _make_subject(0, 200, 0, 300, 100),  # overlaps GT[1]
            _make_subject(1, 0, 0, 100, 100),    # overlaps GT[0]
        ]
        result = match_subjects(gen, gt, iou_threshold=0.5)
        assert result.gen_to_gt[0] == 1
        assert result.gen_to_gt[1] == 0

    def test_no_match_below_threshold(self):
        """Slight overlap below threshold should not match."""
        gt = [_make_subject(0, 0, 0, 100, 100)]
        gen = [_make_subject(0, 90, 90, 200, 200)]
        # Overlap: 10x10 = 100
        # Union: 10000 + (110*110) - 100 = 10000 + 12100 - 100 = 22000
        # IoU: 100/22000 ≈ 0.0045
        result = match_subjects(gen, gt, iou_threshold=0.3)
        assert len(result.gen_to_gt) == 0
        assert result.unmatched_gen == [0]
        assert result.unmatched_gt == [0]

    def test_extra_generated_subjects(self):
        """More generated subjects than GT: extras are unmatched."""
        gt = [_make_subject(0, 0, 0, 100, 100)]
        gen = [
            _make_subject(0, 0, 0, 100, 100),
            _make_subject(1, 200, 0, 300, 100),
        ]
        result = match_subjects(gen, gt, iou_threshold=0.3)
        assert 0 in result.gen_to_gt
        assert result.gen_to_gt[0] == 0
        assert 1 in result.unmatched_gen

    def test_missing_generated_subjects(self):
        """Fewer generated subjects than GT: some GT unmatched."""
        gt = [
            _make_subject(0, 0, 0, 100, 100),
            _make_subject(1, 200, 0, 300, 100),
        ]
        gen = [_make_subject(0, 0, 0, 100, 100)]
        result = match_subjects(gen, gt, iou_threshold=0.3)
        assert result.gen_to_gt[0] == 0
        assert 1 in result.unmatched_gt

    def test_empty_inputs(self):
        result = match_subjects([], [], iou_threshold=0.3)
        assert len(result.gen_to_gt) == 0
