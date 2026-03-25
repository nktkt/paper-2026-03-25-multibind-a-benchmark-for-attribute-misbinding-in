"""
Tests for similarity matrix construction and delta computation.

Verifies S_gt, S_gen, and delta with hand-crafted embedding matrices
to ensure numerical correctness of Eq 1 and Eq 2.
"""

import pytest
import numpy as np

from multibind.evaluation.similarity import (
    build_similarity_matrix,
    compute_delta_matrix,
    compute_all_similarity_matrices,
    SimilarityMatrices,
)
from multibind.evaluation.specialists import cosine_similarity, cosine_similarity_matrix


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-10)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-10)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0, 0.0])
        b = np.array([-1.0, 0.0, 0.0])
        assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-10)

    def test_scaled_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([10.0, 20.0, 30.0])
        assert cosine_similarity(a, b) == pytest.approx(1.0, abs=1e-10)


class TestCosineSimilarityMatrix:
    def test_identity_embeddings(self):
        """Unit vectors as embeddings: sim matrix is identity."""
        emb = np.eye(3)
        sim = cosine_similarity_matrix(emb, emb)
        np.testing.assert_allclose(sim, np.eye(3), atol=1e-10)

    def test_known_2x2(self):
        """
        Hand-crafted 2x2 example:
          e0 = [1, 0]
          e1 = [0, 1]
          sim(e0, e0) = 1, sim(e0, e1) = 0
          sim(e1, e0) = 0, sim(e1, e1) = 1
        """
        emb = np.array([[1.0, 0.0], [0.0, 1.0]])
        sim = cosine_similarity_matrix(emb, emb)
        expected = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(sim, expected, atol=1e-10)

    def test_known_nonorthogonal(self):
        """
        e0 = [1, 1] / sqrt(2)
        e1 = [1, 0]
        sim(e0, e0) = 1, sim(e0, e1) = 1/sqrt(2)
        sim(e1, e0) = 1/sqrt(2), sim(e1, e1) = 1
        """
        e0 = np.array([1.0, 1.0]) / np.sqrt(2)
        e1 = np.array([1.0, 0.0])
        emb = np.array([e0, e1])
        sim = cosine_similarity_matrix(emb, emb)
        expected = np.array([
            [1.0, 1.0 / np.sqrt(2)],
            [1.0 / np.sqrt(2), 1.0],
        ])
        np.testing.assert_allclose(sim, expected, atol=1e-10)

    def test_rectangular(self):
        """Query and reference sets of different sizes."""
        query = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0] / np.sqrt(2)])
        ref = np.array([[1.0, 0.0], [0.0, 1.0]])
        sim = cosine_similarity_matrix(query, ref)
        assert sim.shape == (3, 2)
        np.testing.assert_allclose(sim[0, 0], 1.0, atol=1e-10)
        np.testing.assert_allclose(sim[0, 1], 0.0, atol=1e-10)
        np.testing.assert_allclose(sim[1, 0], 0.0, atol=1e-10)
        np.testing.assert_allclose(sim[1, 1], 1.0, atol=1e-10)


class TestSimilarityMatrices:
    def test_s_gt_self_similarity(self):
        """
        S_gt[i,j] = sim(f_i^gt, f_j^gt)
        With orthogonal embeddings, S_gt should be identity.
        """
        gt_emb = np.eye(3)
        S_gt = build_similarity_matrix(gt_emb, gt_emb)
        np.testing.assert_allclose(S_gt, np.eye(3), atol=1e-10)

    def test_delta_perfect_generation(self):
        """
        When generated embeddings == GT embeddings:
          S_gen = S_gt => delta = 0
        """
        gt_emb = np.array([[1.0, 0.0], [0.0, 1.0]])
        gen_emb = gt_emb.copy()
        S_gt = build_similarity_matrix(gt_emb, gt_emb)
        S_gen = build_similarity_matrix(gen_emb, gt_emb)
        delta = compute_delta_matrix(S_gt, S_gen)
        np.testing.assert_allclose(delta, np.zeros((2, 2)), atol=1e-10)

    def test_delta_with_confusion(self):
        """
        Hand-crafted example where gen subject 0 looks more like GT subject 1.

        GT embeddings (orthogonal):
          f0_gt = [1, 0]
          f1_gt = [0, 1]
          S_gt = [[1, 0], [0, 1]]

        Gen embeddings (subject 0 confused towards GT 1):
          f0_gen = [0.3, 0.95] (normalised)
          f1_gen = [0, 1]
          S_gen[0,0] = cos(f0_gen, f0_gt) = 0.3/norm
          S_gen[0,1] = cos(f0_gen, f1_gt) = 0.95/norm
          S_gen[1,0] = 0
          S_gen[1,1] = 1

        Delta[0,0] = S_gen[0,0] - S_gt[0,0] < 0  (lost identity)
        Delta[0,1] = S_gen[0,1] - S_gt[0,1] > 0  (confusion)
        """
        gt_emb = np.array([[1.0, 0.0], [0.0, 1.0]])
        f0_gen = np.array([0.3, 0.95])
        f0_gen = f0_gen / np.linalg.norm(f0_gen)
        gen_emb = np.array([f0_gen, [0.0, 1.0]])

        result = compute_all_similarity_matrices(gt_emb, gen_emb, dimension_name="test")

        # Check S_gt is identity
        np.testing.assert_allclose(result.S_gt, np.eye(2), atol=1e-10)

        # S_gen[0,0] should be f0_gen[0] (since gt[0] = [1,0])
        np.testing.assert_allclose(result.S_gen[0, 0], f0_gen[0], atol=1e-10)
        # S_gen[0,1] should be f0_gen[1] (since gt[1] = [0,1])
        np.testing.assert_allclose(result.S_gen[0, 1], f0_gen[1], atol=1e-10)

        # Delta[0,0] should be negative (identity loss)
        assert result.delta[0, 0] < 0, f"Expected delta[0,0] < 0, got {result.delta[0, 0]}"
        # Delta[0,1] should be positive (confusion)
        assert result.delta[0, 1] > 0, f"Expected delta[0,1] > 0, got {result.delta[0, 1]}"

        # Delta[1,:] = S_gen[1,:] - S_gt[1,:] = [0,1] - [0,1] = [0,0]
        np.testing.assert_allclose(result.delta[1, :], [0.0, 0.0], atol=1e-10)

    def test_delta_symmetry_properties(self):
        """
        When gen == gt, delta is zero.
        Verify with 3x3 embeddings.
        """
        rng = np.random.RandomState(42)
        gt_emb = rng.randn(3, 10)
        gt_emb = gt_emb / np.linalg.norm(gt_emb, axis=1, keepdims=True)

        result = compute_all_similarity_matrices(gt_emb, gt_emb)
        np.testing.assert_allclose(result.delta, np.zeros((3, 3)), atol=1e-10)

    def test_delta_diagonal_positive_when_closer(self):
        """
        If gen[i] is closer to gt[i] than gt[i] is to itself (impossible for cosine
        with unit vectors since self-sim = 1), but for non-unit vectors or
        different comparisons, delta[i,i] can be checked.

        Here we verify the sign logic: if gen embeddings are perturbed away
        from GT, diagonal delta should be negative.
        """
        gt_emb = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        # Perturb gen away: mix in some of the other direction
        gen_emb = np.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0]])
        gen_emb = gen_emb / np.linalg.norm(gen_emb, axis=1, keepdims=True)

        result = compute_all_similarity_matrices(gt_emb, gen_emb)

        # S_gt diagonal is 1.0 (self-similarity of unit vectors)
        np.testing.assert_allclose(np.diag(result.S_gt), [1.0, 1.0], atol=1e-10)

        # S_gen diagonal should be < 1.0 (gen is not identical to GT)
        assert result.S_gen[0, 0] < 1.0
        assert result.S_gen[1, 1] < 1.0

        # Delta diagonal should be negative
        assert result.delta[0, 0] < 0
        assert result.delta[1, 1] < 0


class TestDeltaMatrixEdgeCases:
    def test_single_subject(self):
        """Edge case: N=1 (only diagonal)."""
        gt = np.array([[1.0, 0.0]])
        gen = np.array([[0.5, 0.5]]) / np.linalg.norm([0.5, 0.5])
        gen = gen.reshape(1, 2)
        S_gt = cosine_similarity_matrix(gt, gt)
        S_gen = cosine_similarity_matrix(gen, gt)
        delta = compute_delta_matrix(S_gt, S_gen)
        assert delta.shape == (1, 1)
        # S_gt[0,0] = 1.0
        # S_gen[0,0] = cos(gen, gt) < 1
        assert delta[0, 0] < 0

    def test_shape_mismatch_raises(self):
        """Delta computation should raise on shape mismatch."""
        with pytest.raises(AssertionError):
            compute_delta_matrix(np.zeros((2, 2)), np.zeros((3, 3)))
