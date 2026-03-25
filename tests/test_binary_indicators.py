"""
Tests for binary indicators: Cons, Conf, Subject outcomes, Image patterns.

All tests use hand-crafted delta matrices with known expected results
to verify numerical correctness of Eq 3-14.
"""

import pytest
import numpy as np

from multibind.evaluation.binary_indicators import (
    compute_cons,
    compute_conf,
    compute_subject_outcomes,
    compute_image_patterns,
    compute_all_binary_indicators,
    SubjectOutcome,
    ImagePattern,
)


class TestCons:
    """Test consistency indicator (Eq 3)."""

    def test_positive_diagonal_above_threshold(self):
        """Cons[i,i] = 1 when Delta[i,i] >= thresh."""
        delta = np.array([[0.5, -0.2], [-0.3, 0.8]])
        cons = compute_cons(delta, thresh_cons=0.0)
        assert cons[0, 0] == 1
        assert cons[1, 1] == 1
        # Off-diagonal always 0
        assert cons[0, 1] == 0
        assert cons[1, 0] == 0

    def test_negative_diagonal(self):
        """Cons[i,i] = 0 when Delta[i,i] < thresh."""
        delta = np.array([[-0.5, 0.2], [0.3, -0.1]])
        cons = compute_cons(delta, thresh_cons=0.0)
        assert cons[0, 0] == 0
        assert cons[1, 1] == 0

    def test_threshold_effect(self):
        """Only diagonal entries >= thresh are consistent."""
        delta = np.array([[0.3, 0.1], [-0.2, 0.7]])
        # With thresh=0.5, only subject 1 is consistent
        cons = compute_cons(delta, thresh_cons=0.5)
        assert cons[0, 0] == 0
        assert cons[1, 1] == 1

    def test_exact_threshold(self):
        """Boundary: Delta[i,i] == thresh should give Cons=1."""
        delta = np.array([[0.5, 0.0], [0.0, 0.3]])
        cons = compute_cons(delta, thresh_cons=0.5)
        assert cons[0, 0] == 1
        assert cons[1, 1] == 0

    def test_3x3(self):
        delta = np.array([
            [0.2, -0.1, 0.0],
            [0.3, -0.5, 0.1],
            [-0.1, 0.4, 0.6],
        ])
        cons = compute_cons(delta, thresh_cons=0.1)
        assert cons[0, 0] == 1  # 0.2 >= 0.1
        assert cons[1, 1] == 0  # -0.5 < 0.1
        assert cons[2, 2] == 1  # 0.6 >= 0.1


class TestConf:
    """Test confusion indicator (Eq 4)."""

    def test_positive_offdiagonal_above_threshold(self):
        """Conf[i,j] = 1 when i!=j and Delta[i,j] >= thresh."""
        delta = np.array([[-0.5, 0.8], [0.6, -0.2]])
        conf = compute_conf(delta, thresh_conf=0.0)
        assert conf[0, 1] == 1  # 0.8 >= 0
        assert conf[1, 0] == 1  # 0.6 >= 0
        # Diagonal always 0
        assert conf[0, 0] == 0
        assert conf[1, 1] == 0

    def test_negative_offdiagonal(self):
        """No confusion when off-diagonal is negative."""
        delta = np.array([[0.5, -0.2], [-0.3, 0.8]])
        conf = compute_conf(delta, thresh_conf=0.0)
        assert conf[0, 1] == 0
        assert conf[1, 0] == 0

    def test_threshold_effect(self):
        delta = np.array([[0.0, 0.3], [0.7, 0.0]])
        conf = compute_conf(delta, thresh_conf=0.5)
        assert conf[0, 1] == 0  # 0.3 < 0.5
        assert conf[1, 0] == 1  # 0.7 >= 0.5

    def test_3x3(self):
        delta = np.array([
            [0.5, 0.3, -0.1],
            [0.8, 0.2, 0.4],
            [0.1, 0.6, 0.9],
        ])
        conf = compute_conf(delta, thresh_conf=0.5)
        # Off-diagonal entries >= 0.5:
        # conf[0,1] = 0 (0.3 < 0.5)
        # conf[0,2] = 0 (-0.1 < 0.5)
        # conf[1,0] = 1 (0.8 >= 0.5)
        # conf[1,2] = 0 (0.4 < 0.5)
        # conf[2,0] = 0 (0.1 < 0.5)
        # conf[2,1] = 1 (0.6 >= 0.5)
        assert conf[0, 1] == 0
        assert conf[0, 2] == 0
        assert conf[1, 0] == 1
        assert conf[1, 2] == 0
        assert conf[2, 0] == 0
        assert conf[2, 1] == 1
        # Diagonal always 0
        for i in range(3):
            assert conf[i, i] == 0


class TestSubjectOutcomes:
    """Test Eq 5-8."""

    def test_all_success(self):
        """Both subjects consistent, no confusion => both Success."""
        cons = np.array([[1, 0], [0, 1]])
        conf = np.array([[0, 0], [0, 0]])
        outcomes, success, confused, inconsistent, drift = compute_subject_outcomes(cons, conf)
        assert list(success) == [True, True]
        assert list(confused) == [False, False]
        assert list(inconsistent) == [False, False]
        assert list(drift) == [False, False]
        assert outcomes == [SubjectOutcome.SUCCESS, SubjectOutcome.SUCCESS]

    def test_confused_subject(self):
        """Subject 0 has confusion with subject 1."""
        cons = np.array([[1, 0], [0, 1]])
        conf = np.array([[0, 1], [0, 0]])  # subject 0 confused with GT 1
        outcomes, success, confused, inconsistent, drift = compute_subject_outcomes(cons, conf)
        # Subject 0: Cons[0,0]=1, Conf[0,1]=1 => Confused_0 = True
        # Success_0 = Cons[0,0] AND NOT Confused_0 = True AND False = False
        assert confused[0] == True
        assert success[0] == False
        # Subject 1: Cons[1,1]=1, no off-diagonal conf => Success
        assert success[1] == True
        assert confused[1] == False

    def test_inconsistent_subject(self):
        """Subject 0 not consistent, no confusion => Drift."""
        cons = np.array([[0, 0], [0, 1]])
        conf = np.array([[0, 0], [0, 0]])
        outcomes, success, confused, inconsistent, drift = compute_subject_outcomes(cons, conf)
        # Subject 0: Cons[0,0]=0 => Inconsistent_0 = True
        # Not confused => Drift_0 = True
        assert inconsistent[0] == True
        assert drift[0] == True
        assert success[0] == False
        assert outcomes[0] == SubjectOutcome.DRIFT

    def test_confused_and_inconsistent(self):
        """Subject 0: inconsistent AND confused."""
        cons = np.array([[0, 0], [0, 1]])
        conf = np.array([[0, 1], [0, 0]])
        outcomes, success, confused, inconsistent, drift = compute_subject_outcomes(cons, conf)
        # Subject 0: Cons[0,0]=0 => Inconsistent
        # Conf[0,1]=1 => Confused
        # Drift = Inconsistent AND NOT Confused = True AND False = False
        assert confused[0] == True
        assert inconsistent[0] == True
        assert drift[0] == False
        assert success[0] == False
        assert outcomes[0] == SubjectOutcome.CONFUSED

    def test_3_subjects_mixed(self):
        """3 subjects: 0=Success, 1=Confused, 2=Drift."""
        cons = np.diag([1, 1, 0])  # Subject 2 inconsistent
        conf = np.array([
            [0, 0, 0],
            [0, 0, 1],  # Subject 1 confused with GT 2
            [0, 0, 0],
        ])
        outcomes, success, confused, inconsistent, drift = compute_subject_outcomes(cons, conf)
        assert outcomes[0] == SubjectOutcome.SUCCESS
        assert outcomes[1] == SubjectOutcome.CONFUSED
        assert outcomes[2] == SubjectOutcome.DRIFT


class TestImagePatterns:
    """Test Eq 9-14."""

    def test_perfect(self):
        """All subjects successful => Perfect pattern."""
        cons = np.array([[1, 0], [0, 1]])
        conf = np.array([[0, 0], [0, 0]])
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        assert pattern == ImagePattern.PERFECT
        assert n_conf == 0

    def test_swap_2x2(self):
        """
        Classic swap: subjects 0 and 1 are swapped.
        Cons[0,0]=0, Cons[1,1]=0
        Conf[0,1]=1, Conf[1,0]=1
        M = [[0,1],[1,0]]
        r = [1, 1], c = [1, 1]
        n_conf = 2 > 0, max(r) = 1, max(c) = 1
        => Swap
        """
        cons = np.array([[0, 0], [0, 0]])
        conf = np.array([[0, 1], [1, 0]])
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        assert pattern == ImagePattern.SWAP
        assert n_conf == 2
        np.testing.assert_array_equal(r, [1, 1])
        np.testing.assert_array_equal(c, [1, 1])

    def test_dominance(self):
        """
        All generated subjects resemble GT subject 1.
        Cons: no diagonal matches
        Conf[0,1]=1 (gen 0 looks like GT 1)
        Conf[1,_]: nothing off-diagonal, but Cons[1,1]=1

        Actually for dominance: c_j == |I| for some unique j.
        Let's use:
          M[0,1]=1, M[1,1]=1 => c_1 = 2 == |I| = 2
          and c_0 = 0 != 2
        """
        cons = np.array([[0, 0], [0, 1]])  # only subject 1 consistent
        conf = np.array([[0, 1], [0, 0]])  # subject 0 confused with GT 1
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        # M = [[0,1],[0,1]], r = [1, 1], c = [0, 2]
        # c[1] = 2 == |I| = 2 => Dominance
        assert pattern == ImagePattern.DOMINANCE
        np.testing.assert_array_equal(c, [0, 2])

    def test_blending(self):
        """
        Subject 0 maps to both GT 0 and GT 1.
        Cons[0,0]=1, Conf[0,1]=1
        => M[0,:] = [1, 1], r_0 = 2 >= 2 => Blending
        """
        cons = np.array([[1, 0], [0, 0]])
        conf = np.array([[0, 1], [0, 0]])
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        assert pattern == ImagePattern.BLENDING
        assert r[0] == 2

    def test_3x3_swap(self):
        """
        3 subjects with a cyclic permutation:
        Gen 0 -> GT 1, Gen 1 -> GT 2, Gen 2 -> GT 0
        Each row and col has exactly one entry.
        """
        cons = np.zeros((3, 3), dtype=np.int32)
        conf = np.array([
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 0],
        ], dtype=np.int32)
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        assert pattern == ImagePattern.SWAP
        assert n_conf == 3
        np.testing.assert_array_equal(r, [1, 1, 1])
        np.testing.assert_array_equal(c, [1, 1, 1])

    def test_3x3_dominance(self):
        """All 3 generated subjects match GT subject 0."""
        cons = np.array([
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ], dtype=np.int32)
        conf = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
        ], dtype=np.int32)
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        # M[0,0]=1, M[1,0]=1, M[2,0]=1
        # c[0] = 3 == |I| = 3 => Dominance
        assert pattern == ImagePattern.DOMINANCE
        assert c[0] == 3

    def test_other_pattern(self):
        """Pattern that doesn't match Swap, Dominance, or Blending."""
        # Only one off-diagonal conf, r=[0,1], c=[1,0], max_r=1, max_c=1
        # n_conf=1>0, max_r<=1, max_c<=1 => This IS Swap actually
        # Need a case with n_conf>0 and max_c>1 but <|I| and max_r<2
        # 3x3: Conf[1,0]=1, Conf[2,0]=1
        # r=[0,1,1], c=[2,0,0], max_r=1, max_c=2
        # n_conf=2>0, max_r=1 (not >=2 => not Blending)
        # c[0]=2 but |I|=3, so no dominance (need c_j==3)
        # max_r<=1, max_c=2>1 => NOT Swap
        # => OTHER
        cons = np.zeros((3, 3), dtype=np.int32)
        conf = np.array([
            [0, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
        ], dtype=np.int32)
        pattern, M, r, c, n_conf = compute_image_patterns(cons, conf)
        assert pattern == ImagePattern.OTHER


class TestComputeAllBinaryIndicators:
    def test_perfect_generation(self):
        """
        Delta with positive diagonal and negative off-diagonal
        => All subjects successful, Perfect image pattern.
        """
        delta = np.array([[0.5, -0.3], [-0.2, 0.6]])
        result = compute_all_binary_indicators(delta, thresh_cons=0.0, thresh_conf=0.0)
        # Cons: diag positive => [1,0;0,1]
        np.testing.assert_array_equal(np.diag(result.cons), [1, 1])
        # Conf: off-diag negative => no confusion
        assert result.conf.sum() == 0
        assert result.image_pattern == ImagePattern.PERFECT
        assert all(o == SubjectOutcome.SUCCESS for o in result.subject_outcomes)

    def test_swap_scenario(self):
        """
        Delta indicating subjects are swapped:
          Delta[0,0] < 0, Delta[0,1] > 0
          Delta[1,1] < 0, Delta[1,0] > 0
        """
        delta = np.array([[-0.3, 0.8], [0.7, -0.4]])
        result = compute_all_binary_indicators(delta, thresh_cons=0.0, thresh_conf=0.0)
        # Cons: diag negative => [0,0;0,0]
        np.testing.assert_array_equal(np.diag(result.cons), [0, 0])
        # Conf: off-diag positive
        assert result.conf[0, 1] == 1
        assert result.conf[1, 0] == 1
        assert result.image_pattern == ImagePattern.SWAP
