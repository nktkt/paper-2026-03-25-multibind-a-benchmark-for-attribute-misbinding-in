"""Tests for holistic image-level metrics."""

import pytest
import numpy as np

from multibind.evaluation.holistic import (
    cosine_sim,
    compute_fid,
    compute_clip_i_similarity,
    compute_dino_similarity,
    compute_aesthetic_score,
    compute_holistic_metrics,
)


class TestCosineSim:
    def test_identical(self):
        v = np.array([1.0, 2.0, 3.0])
        assert cosine_sim(v, v) == pytest.approx(1.0, abs=1e-10)

    def test_orthogonal(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_sim(a, b) == pytest.approx(0.0, abs=1e-10)

    def test_zero_vector(self):
        a = np.array([0.0, 0.0])
        b = np.array([1.0, 2.0])
        assert cosine_sim(a, b) == pytest.approx(0.0, abs=1e-10)


class TestFID:
    def test_identical_distributions(self):
        """FID between identical feature sets should be ~0."""
        rng = np.random.RandomState(42)
        features = rng.randn(100, 64)
        fid = compute_fid(features, features)
        assert fid == pytest.approx(0.0, abs=1e-3)

    def test_different_distributions_positive(self):
        """FID between different distributions should be positive."""
        rng = np.random.RandomState(42)
        real = rng.randn(100, 32)
        gen = rng.randn(100, 32) + 5.0  # Shifted mean
        fid = compute_fid(real, gen)
        assert fid > 0

    def test_shifted_mean(self):
        """FID should increase with mean shift."""
        rng = np.random.RandomState(42)
        real = rng.randn(200, 16)
        gen_small_shift = real + 1.0
        gen_large_shift = real + 5.0
        fid_small = compute_fid(real, gen_small_shift)
        fid_large = compute_fid(real, gen_large_shift)
        assert fid_large > fid_small


class TestCLIPISimilarity:
    def test_identical_features(self):
        features = np.array([[1.0, 0.0], [0.0, 1.0]])
        result = compute_clip_i_similarity(features, features)
        assert result == pytest.approx(1.0, abs=1e-10)

    def test_orthogonal_features(self):
        gt = np.array([[1.0, 0.0], [0.0, 1.0]])
        gen = np.array([[0.0, 1.0], [1.0, 0.0]])
        result = compute_clip_i_similarity(gt, gen)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_empty(self):
        result = compute_clip_i_similarity(
            np.zeros((0, 10)), np.zeros((0, 10))
        )
        assert result == 0.0


class TestDINOSimilarity:
    def test_identical(self):
        features = np.random.randn(5, 32)
        result = compute_dino_similarity(features, features)
        assert result == pytest.approx(1.0, abs=1e-10)


class TestAestheticScore:
    def test_with_weights(self):
        features = np.array([[1.0, 2.0], [3.0, 4.0]])
        weights = np.array([1.0, 0.5])
        bias = 0.1
        # Scores: [1*1 + 2*0.5 + 0.1, 3*1 + 4*0.5 + 0.1] = [2.1, 5.1]
        # Mean = 3.6
        result = compute_aesthetic_score(features, weights, bias)
        assert result == pytest.approx(3.6, abs=1e-10)

    def test_without_weights(self):
        """Without weights, uses norm-based proxy."""
        features = np.array([[3.0, 4.0]])  # norm = 5
        result = compute_aesthetic_score(features)
        assert result > 0

    def test_empty(self):
        result = compute_aesthetic_score(np.zeros((0, 10)))
        assert result == 0.0


class TestComputeHolisticMetrics:
    def test_all_metrics(self):
        rng = np.random.RandomState(42)
        n = 50
        d = 32
        gt_clip = rng.randn(n, d)
        gen_clip = gt_clip + rng.randn(n, d) * 0.1  # Small perturbation
        gt_dino = rng.randn(n, d)
        gen_dino = gt_dino + rng.randn(n, d) * 0.1
        real_inc = rng.randn(n, d)
        gen_inc = real_inc + rng.randn(n, d) * 0.5
        aes_feat = rng.randn(n, d)

        metrics = compute_holistic_metrics(
            gt_clip_features=gt_clip,
            gen_clip_features=gen_clip,
            gt_dino_features=gt_dino,
            gen_dino_features=gen_dino,
            real_inception_features=real_inc,
            gen_inception_features=gen_inc,
            aesthetic_features=aes_feat,
        )
        assert metrics.clip_i_similarity is not None
        assert metrics.dino_similarity is not None
        assert metrics.fid is not None
        assert metrics.aesthetic_score is not None
        assert metrics.fid > 0

    def test_partial_inputs(self):
        """Only provide some features."""
        rng = np.random.RandomState(42)
        gt_clip = rng.randn(10, 16)
        gen_clip = rng.randn(10, 16)
        metrics = compute_holistic_metrics(
            gt_clip_features=gt_clip,
            gen_clip_features=gen_clip,
        )
        assert metrics.clip_i_similarity is not None
        assert metrics.fid is None
        assert metrics.dino_similarity is None

    def test_no_inputs(self):
        metrics = compute_holistic_metrics()
        assert metrics.fid is None
        assert metrics.clip_i_similarity is None
        assert metrics.dino_similarity is None
        assert metrics.aesthetic_score is None
