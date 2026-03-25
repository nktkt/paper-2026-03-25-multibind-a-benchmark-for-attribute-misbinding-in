"""Tests for the full MultiBind benchmark runner."""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from multibind.config import MultibindConfig, AttributeDimension, ThresholdConfig
from multibind.data.schema import (
    BoundingBox,
    SubjectCrop,
    EntityIndexedPrompt,
    MultibindInstance,
)
from multibind.evaluation.benchmark import (
    MultibindBenchmark,
    InstanceResult,
    BenchmarkResult,
    DimensionResult,
)


def _make_instance(instance_id: str, n: int = 2) -> MultibindInstance:
    subjects = [
        SubjectCrop(
            subject_id=i,
            label=f"subject_{i}",
            bbox=BoundingBox(x1=i * 100, y1=0, x2=(i + 1) * 100, y2=100),
        )
        for i in range(n)
    ]
    prompt = EntityIndexedPrompt(
        text=" and ".join(f"{{e{i}}}" for i in range(n)),
        entity_map={i: f"person {i}" for i in range(n)},
    )
    return MultibindInstance(
        instance_id=instance_id,
        image_path="/tmp/dummy.png",
        num_subjects=n,
        subjects=subjects,
        prompt=prompt,
    )


class TestMultibindBenchmark:
    def test_initialization(self):
        benchmark = MultibindBenchmark()
        assert len(benchmark._specialists) == 4
        assert "face_identity" in benchmark._specialists
        assert "appearance" in benchmark._specialists
        assert "pose" in benchmark._specialists
        assert "expression" in benchmark._specialists

    def test_evaluate_single_instance(self):
        """Evaluate a single instance with synthetic crops."""
        benchmark = MultibindBenchmark()
        instance = _make_instance("test_001", n=2)

        rng = np.random.RandomState(42)
        gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
        gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]

        result = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops
        )

        assert result.instance_id == "test_001"
        assert result.num_subjects == 2
        assert len(result.dimension_results) == 4

        for dim_name, dim_result in result.dimension_results.items():
            assert dim_result.sim_matrices.S_gt.shape == (2, 2)
            assert dim_result.sim_matrices.S_gen.shape == (2, 2)
            assert dim_result.sim_matrices.delta.shape == (2, 2)
            assert len(dim_result.binary_indicators.subject_outcomes) == 2
            assert isinstance(dim_result.js_shift, float)

    def test_evaluate_identical_crops(self):
        """When gen crops == gt crops, expect delta ≈ 0 and high success."""
        benchmark = MultibindBenchmark()
        instance = _make_instance("test_identical", n=2)

        rng = np.random.RandomState(123)
        crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]

        result = benchmark.evaluate_instance(
            instance, gt_crops=crops, gen_crops=crops
        )

        for dim_name, dim_result in result.dimension_results.items():
            # Delta should be exactly 0 when crops are identical
            np.testing.assert_allclose(
                dim_result.sim_matrices.delta,
                np.zeros((2, 2)),
                atol=1e-10,
                err_msg=f"Delta not zero for {dim_name}",
            )
            # JS shift should be 0
            assert dim_result.js_shift == pytest.approx(0.0, abs=1e-10), (
                f"JS shift not zero for {dim_name}"
            )

    def test_evaluate_batch(self):
        """Evaluate multiple instances and check aggregate."""
        benchmark = MultibindBenchmark()
        instances = [_make_instance(f"batch_{i}", n=2) for i in range(3)]

        rng = np.random.RandomState(42)
        gt_crops_list = [
            [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
            for _ in range(3)
        ]
        gen_crops_list = [
            [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
            for _ in range(3)
        ]

        result = benchmark.evaluate_batch(
            instances,
            gt_crops_list=gt_crops_list,
            gen_crops_list=gen_crops_list,
        )

        assert len(result.instance_results) == 3
        assert "num_instances" in result.aggregate
        assert result.aggregate["num_instances"] == 3
        assert "per_dimension" in result.aggregate
        assert "face_identity" in result.aggregate["per_dimension"]

    def test_evaluate_3_subjects(self):
        """Evaluate with 3 subjects."""
        benchmark = MultibindBenchmark()
        instance = _make_instance("test_3subj", n=3)

        rng = np.random.RandomState(99)
        gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(3)]
        gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(3)]

        result = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops
        )

        assert result.num_subjects == 3
        for dim_result in result.dimension_results.values():
            assert dim_result.sim_matrices.S_gt.shape == (3, 3)
            assert len(dim_result.binary_indicators.subject_outcomes) == 3

    def test_result_serialisation(self):
        """Verify results can be serialised to dict."""
        benchmark = MultibindBenchmark()
        instance = _make_instance("test_serial", n=2)

        rng = np.random.RandomState(42)
        gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
        gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]

        result = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops
        )

        d = result.to_dict()
        assert d["instance_id"] == "test_serial"
        assert d["num_subjects"] == 2
        assert "dimensions" in d
        assert "face_identity" in d["dimensions"]

    def test_save_results(self):
        """Test saving results to JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark = MultibindBenchmark()
            instance = _make_instance("test_save", n=2)

            rng = np.random.RandomState(42)
            gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
            gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]

            inst_result = benchmark.evaluate_instance(
                instance, gt_crops=gt_crops, gen_crops=gen_crops
            )

            bench_result = BenchmarkResult(
                instance_results=[inst_result],
                aggregate={"num_instances": 1},
            )

            output_path = Path(tmpdir) / "results.json"
            bench_result.save(output_path)
            assert output_path.exists()

            import json
            with open(output_path) as f:
                data = json.load(f)
            assert data["num_instances"] == 1

    def test_custom_thresholds(self):
        """Verify custom thresholds affect binary indicators."""
        config = MultibindConfig()
        # Set high thresholds so nothing passes
        for dim in AttributeDimension:
            config.evaluation.thresholds[dim] = ThresholdConfig(
                thresh_cons=100.0,
                thresh_conf=100.0,
            )

        benchmark = MultibindBenchmark(config)
        instance = _make_instance("test_thresh", n=2)

        rng = np.random.RandomState(42)
        gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
        gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]

        result = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops
        )

        for dim_result in result.dimension_results.values():
            # With thresh=100, nothing should be consistent or confused
            assert dim_result.binary_indicators.cons.sum() == 0
            assert dim_result.binary_indicators.conf.sum() == 0
            # All subjects should be drift (inconsistent, not confused)
            assert all(dim_result.binary_indicators.drift)
