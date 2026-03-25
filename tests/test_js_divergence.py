"""
Tests for JS divergence computation.

Verifies Eq 15-16 with hand-crafted similarity matrices.
"""

import pytest
import numpy as np

from multibind.evaluation.js_divergence import (
    row_softmax,
    kl_divergence,
    js_divergence,
    js_divergence_per_row,
    js_divergence_shift,
)


class TestRowSoftmax:
    def test_uniform_input(self):
        """Equal values => uniform distribution."""
        S = np.array([[1.0, 1.0, 1.0]])
        q = row_softmax(S)
        np.testing.assert_allclose(q[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-10)

    def test_one_hot(self):
        """Large value dominates softmax."""
        S = np.array([[100.0, 0.0]])
        q = row_softmax(S)
        assert q[0, 0] > 0.99
        assert q[0, 1] < 0.01

    def test_row_sums_to_one(self):
        """Each row should sum to 1."""
        S = np.array([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
        q = row_softmax(S)
        np.testing.assert_allclose(q.sum(axis=1), [1.0, 1.0], atol=1e-10)

    def test_numerical_stability(self):
        """Large values should not cause overflow."""
        S = np.array([[1000.0, 1001.0, 999.0]])
        q = row_softmax(S)
        assert np.all(np.isfinite(q))
        np.testing.assert_allclose(q.sum(axis=1), [1.0], atol=1e-10)

    def test_identity_matrix(self):
        """
        S = [[1, 0], [0, 1]]
        Row 0: softmax([1, 0]) = [e/(e+1), 1/(e+1)]
        Row 1: softmax([0, 1]) = [1/(e+1), e/(e+1)]
        """
        S = np.array([[1.0, 0.0], [0.0, 1.0]])
        q = row_softmax(S)
        e = np.exp(1.0)
        expected_high = e / (e + 1)
        expected_low = 1 / (e + 1)
        np.testing.assert_allclose(q[0, 0], expected_high, atol=1e-10)
        np.testing.assert_allclose(q[0, 1], expected_low, atol=1e-10)
        np.testing.assert_allclose(q[1, 0], expected_low, atol=1e-10)
        np.testing.assert_allclose(q[1, 1], expected_high, atol=1e-10)


class TestKLDivergence:
    def test_identical_distributions(self):
        p = np.array([0.5, 0.5])
        assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_known_value(self):
        """KL([1,0] || [0.5, 0.5]) = log(1/0.5) = log(2)."""
        p = np.array([1.0, 0.0])
        q = np.array([0.5, 0.5])
        # KL = 1*log(1/0.5) + 0*log(0/0.5) = log(2)
        # But with clipping, p[1] is clipped to 1e-30 and q is 0.5
        # So ≈ log(2) within tolerance
        result = kl_divergence(p, q)
        assert result == pytest.approx(np.log(2), abs=1e-6)

    def test_non_negative(self):
        """KL divergence is always non-negative."""
        rng = np.random.RandomState(42)
        for _ in range(10):
            p = rng.dirichlet([1, 1, 1])
            q = rng.dirichlet([1, 1, 1])
            assert kl_divergence(p, q) >= -1e-10


class TestJSDivergence:
    def test_identical_distributions(self):
        """JS(P || P) = 0."""
        p = np.array([0.3, 0.7])
        assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-10)

    def test_different_distributions_positive(self):
        """JS should be positive for different distributions."""
        p = np.array([0.9, 0.1])
        q = np.array([0.1, 0.9])
        result = js_divergence(p, q)
        assert result > 0

    def test_symmetric(self):
        """JS is symmetric: JS(P||Q) == JS(Q||P)."""
        p = np.array([0.8, 0.2])
        q = np.array([0.3, 0.7])
        assert js_divergence(p, q) == pytest.approx(js_divergence(q, p), abs=1e-10)

    def test_bounded(self):
        """JS divergence is bounded by ln(2) for binary distributions."""
        p = np.array([1.0, 0.0])
        q = np.array([0.0, 1.0])
        result = js_divergence(p, q)
        # Maximum JS is ln(2) ≈ 0.6931
        assert result <= np.log(2) + 1e-6

    def test_uniform_vs_peaked(self):
        """JS between uniform and peaked distribution."""
        uniform = np.array([0.25, 0.25, 0.25, 0.25])
        peaked = np.array([0.97, 0.01, 0.01, 0.01])
        result = js_divergence(uniform, peaked)
        assert 0 < result < np.log(2)


class TestJSDivergenceShift:
    def test_identical_matrices_zero_shift(self):
        """When S_gt == S_gen, JS shift should be 0."""
        S = np.array([[0.9, 0.1], [0.1, 0.9]])
        shift = js_divergence_shift(S, S)
        assert shift == pytest.approx(0.0, abs=1e-10)

    def test_different_matrices_positive_shift(self):
        """Different S_gt and S_gen should give positive shift."""
        S_gt = np.array([[0.9, 0.1], [0.1, 0.9]])
        S_gen = np.array([[0.1, 0.9], [0.9, 0.1]])  # Swapped
        shift = js_divergence_shift(S_gt, S_gen)
        assert shift > 0

    def test_per_row_values(self):
        """Verify per-row JS values for a known case."""
        S_gt = np.array([[1.0, 0.0], [0.0, 1.0]])
        S_gen = np.array([[1.0, 0.0], [0.0, 1.0]])  # Identical
        per_row = js_divergence_per_row(S_gt, S_gen)
        np.testing.assert_allclose(per_row, [0.0, 0.0], atol=1e-10)

    def test_swap_gives_high_shift(self):
        """
        Complete swap: S_gen rows are reversed from S_gt.
        This should give a high JS shift.
        """
        S_gt = np.array([[5.0, -1.0], [-1.0, 5.0]])
        S_gen = np.array([[-1.0, 5.0], [5.0, -1.0]])
        shift = js_divergence_shift(S_gt, S_gen)
        # With these extreme values, softmax will concentrate
        # and the swap should give significant shift
        assert shift > 0.1

    def test_partial_confusion_moderate_shift(self):
        """
        One subject confused, one correct.
        Should give moderate shift.
        """
        S_gt = np.array([[0.9, 0.1], [0.1, 0.9]])
        S_gen = np.array([[0.9, 0.1], [0.5, 0.5]])  # Subject 1 confused
        shift = js_divergence_shift(S_gt, S_gen)
        per_row = js_divergence_per_row(S_gt, S_gen)
        # Row 0 identical => JS ≈ 0
        assert per_row[0] == pytest.approx(0.0, abs=1e-10)
        # Row 1 different => JS > 0
        assert per_row[1] > 0
        # Average is half of row 1's JS
        assert shift == pytest.approx(per_row.mean(), abs=1e-10)

    def test_3x3_js_shift(self):
        """3x3 case: only row 0 differs."""
        S_gt = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        S_gen = np.array([
            [0.0, 1.0, 0.0],  # row 0 shifted
            [0.0, 1.0, 0.0],  # same as GT
            [0.0, 0.0, 1.0],  # same as GT
        ])
        per_row = js_divergence_per_row(S_gt, S_gen)
        # Row 0: different
        assert per_row[0] > 0
        # Row 1: identical
        assert per_row[1] == pytest.approx(0.0, abs=1e-10)
        # Row 2: identical
        assert per_row[2] == pytest.approx(0.0, abs=1e-10)
        # Average
        shift = js_divergence_shift(S_gt, S_gen)
        assert shift == pytest.approx(per_row[0] / 3.0, abs=1e-10)
