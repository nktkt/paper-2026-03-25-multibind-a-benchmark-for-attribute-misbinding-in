"""
Full MultiBind benchmark runner.

Orchestrates the entire evaluation pipeline:
1. Load/prepare instances
2. Match generated subjects to GT slots
3. Extract embeddings via specialists
4. Build similarity matrices and compute delta
5. Compute binary indicators per dimension
6. Compute JS divergence shift per dimension
7. Compute holistic metrics
8. Aggregate and report results
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from multibind.config import (
    AttributeDimension,
    EvaluationConfig,
    MultibindConfig,
    ThresholdConfig,
)
from multibind.data.schema import MultibindInstance, SubjectCrop
from multibind.evaluation.matching import MatchResult, match_subjects
from multibind.evaluation.specialists import DimensionSpecialist, create_specialist
from multibind.evaluation.similarity import SimilarityMatrices, compute_all_similarity_matrices
from multibind.evaluation.binary_indicators import (
    BinaryIndicatorResult,
    ImagePattern,
    SubjectOutcome,
    compute_all_binary_indicators,
)
from multibind.evaluation.js_divergence import js_divergence_shift
from multibind.evaluation.holistic import HolisticMetrics, compute_holistic_metrics


@dataclass
class DimensionResult:
    """Results for a single attribute dimension on a single instance."""

    dimension: str
    sim_matrices: SimilarityMatrices
    binary_indicators: BinaryIndicatorResult
    js_shift: float

    def to_dict(self) -> dict[str, Any]:
        n = self.sim_matrices.S_gt.shape[0]
        return {
            "dimension": self.dimension,
            "S_gt": self.sim_matrices.S_gt.tolist(),
            "S_gen": self.sim_matrices.S_gen.tolist(),
            "delta": self.sim_matrices.delta.tolist(),
            "cons": self.binary_indicators.cons.tolist(),
            "conf": self.binary_indicators.conf.tolist(),
            "subject_outcomes": [o.value for o in self.binary_indicators.subject_outcomes],
            "image_pattern": self.binary_indicators.image_pattern.value,
            "success_rate": float(self.binary_indicators.success.sum()) / n if n > 0 else 0.0,
            "confusion_rate": float(self.binary_indicators.confused.sum()) / n if n > 0 else 0.0,
            "drift_rate": float(self.binary_indicators.drift.sum()) / n if n > 0 else 0.0,
            "js_shift": self.js_shift,
            "n_conf": self.binary_indicators.n_conf,
        }


@dataclass
class InstanceResult:
    """Full evaluation results for a single MultiBind instance."""

    instance_id: str
    num_subjects: int
    match_result: MatchResult
    dimension_results: dict[str, DimensionResult] = field(default_factory=dict)
    holistic: Optional[HolisticMetrics] = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "instance_id": self.instance_id,
            "num_subjects": self.num_subjects,
            "num_matched": len(self.match_result.gen_to_gt),
            "num_unmatched_gen": len(self.match_result.unmatched_gen),
            "num_unmatched_gt": len(self.match_result.unmatched_gt),
            "dimensions": {},
        }
        for dim_name, dim_result in self.dimension_results.items():
            result["dimensions"][dim_name] = dim_result.to_dict()
        if self.holistic:
            result["holistic"] = self.holistic.to_dict()
        return result


@dataclass
class BenchmarkResult:
    """Aggregated results across all instances."""

    instance_results: list[InstanceResult] = field(default_factory=list)
    aggregate: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_instances": len(self.instance_results),
            "aggregate": self.aggregate,
            "instances": [r.to_dict() for r in self.instance_results],
        }

    def save(self, path: str | Path) -> None:
        """Save results as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


class MultibindBenchmark:
    """
    Full MultiBind benchmark runner.

    Evaluates a set of instances with generated images against GT,
    computing all metrics defined in the paper.
    """

    def __init__(self, config: MultibindConfig | None = None) -> None:
        self.config = config or MultibindConfig()
        self.eval_config = self.config.evaluation
        self._specialists: dict[str, DimensionSpecialist] = {}
        self._init_specialists()

    def _init_specialists(self) -> None:
        """Initialise dimension specialists from config."""
        for dim, spec_cfg in self.eval_config.specialists.items():
            self._specialists[dim.value] = create_specialist(
                dimension=dim.value,
                model_name=spec_cfg.model_name,
                device=spec_cfg.device,
                use_fallback=spec_cfg.use_fallback,
            )

    def evaluate_instance(
        self,
        instance: MultibindInstance,
        gt_crops: list[np.ndarray] | None = None,
        gen_crops: list[np.ndarray] | None = None,
        gen_subjects: list[SubjectCrop] | None = None,
    ) -> InstanceResult:
        """
        Evaluate a single MultiBind instance.

        Parameters
        ----------
        instance : MultibindInstance
            The benchmark instance with GT data.
        gt_crops : list of (H,W,3) arrays, optional
            Pre-loaded GT subject crops. If None, placeholder random images are used.
        gen_crops : list of (H,W,3) arrays, optional
            Pre-loaded generated subject crops (matched to GT order).
        gen_subjects : list[SubjectCrop], optional
            Generated subjects for matching. If None, uses instance.generated_subjects.

        Returns
        -------
        InstanceResult
        """
        n = instance.num_subjects

        # --- Step 1: Match generated subjects to GT slots ---
        if gen_subjects is None:
            gen_subjects = instance.generated_subjects

        if gen_subjects is not None and gen_subjects:
            match_result = match_subjects(
                gen_subjects=gen_subjects,
                gt_subjects=instance.subjects,
                iou_threshold=self.eval_config.iou_match_threshold,
            )
        else:
            # If no generated subjects provided, assume 1-to-1 matching
            match_result = MatchResult(
                gen_to_gt={i: i for i in range(n)},
                iou_matrix=np.eye(n),
                matched_ious={i: 1.0 for i in range(n)},
                unmatched_gen=[],
                unmatched_gt=[],
            )

        # --- Step 2: Prepare crops ---
        if gt_crops is None:
            # Generate placeholder crops for testing
            rng = np.random.RandomState(hash(instance.instance_id) & 0xFFFFFFFF)
            gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(n)]

        if gen_crops is None:
            # Use same as GT if not provided (perfect generation scenario)
            rng = np.random.RandomState((hash(instance.instance_id) + 1) & 0xFFFFFFFF)
            gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(n)]

        # Reorder gen_crops according to matching
        matched_gen_crops: list[np.ndarray] = []
        matched_gt_crops: list[np.ndarray] = []

        if match_result.gen_to_gt:
            # Build ordered lists based on GT subject indices
            gt_id_to_crop: dict[int, np.ndarray] = {}
            for subj, crop in zip(instance.subjects, gt_crops):
                gt_id_to_crop[subj.subject_id] = crop

            gen_by_gt: dict[int, np.ndarray] = {}
            for gen_idx, gt_id in match_result.gen_to_gt.items():
                if gen_idx < len(gen_crops):
                    gen_by_gt[gt_id] = gen_crops[gen_idx]

            for gt_id in sorted(gt_id_to_crop.keys()):
                matched_gt_crops.append(gt_id_to_crop[gt_id])
                if gt_id in gen_by_gt:
                    matched_gen_crops.append(gen_by_gt[gt_id])
                else:
                    # No match: use random placeholder
                    matched_gen_crops.append(
                        np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                    )
        else:
            matched_gt_crops = list(gt_crops[:n])
            matched_gen_crops = list(gen_crops[:n])

        n_matched = len(matched_gt_crops)

        # --- Step 3: Evaluate each dimension ---
        dimension_results: dict[str, DimensionResult] = {}

        for dim_name, specialist in self._specialists.items():
            # Extract embeddings
            gt_embs = specialist.extract_embeddings(matched_gt_crops)
            gen_embs = specialist.extract_embeddings(matched_gen_crops)

            # Build similarity matrices (Eq 1-2)
            sim_mats = compute_all_similarity_matrices(
                gt_embs, gen_embs, specialist, dim_name
            )

            # Get thresholds for this dimension
            dim_enum = AttributeDimension(dim_name)
            thresh = self.eval_config.thresholds.get(dim_enum, ThresholdConfig())

            # Binary indicators (Eq 3-14)
            bin_ind = compute_all_binary_indicators(
                sim_mats.delta,
                thresh_cons=thresh.thresh_cons,
                thresh_conf=thresh.thresh_conf,
                dimension=dim_name,
            )

            # JS divergence shift (Eq 15-16)
            js_shift = js_divergence_shift(sim_mats.S_gt, sim_mats.S_gen)

            dimension_results[dim_name] = DimensionResult(
                dimension=dim_name,
                sim_matrices=sim_mats,
                binary_indicators=bin_ind,
                js_shift=js_shift,
            )

        return InstanceResult(
            instance_id=instance.instance_id,
            num_subjects=n,
            match_result=match_result,
            dimension_results=dimension_results,
        )

    def evaluate_batch(
        self,
        instances: list[MultibindInstance],
        gt_crops_list: list[list[np.ndarray]] | None = None,
        gen_crops_list: list[list[np.ndarray]] | None = None,
    ) -> BenchmarkResult:
        """
        Evaluate a batch of MultiBind instances.

        Parameters
        ----------
        instances : list of MultibindInstance
        gt_crops_list : list of crop lists per instance
        gen_crops_list : list of gen crop lists per instance

        Returns
        -------
        BenchmarkResult with per-instance and aggregate metrics
        """
        results: list[InstanceResult] = []

        for idx, instance in enumerate(instances):
            gt_crops = gt_crops_list[idx] if gt_crops_list else None
            gen_crops = gen_crops_list[idx] if gen_crops_list else None

            result = self.evaluate_instance(
                instance, gt_crops=gt_crops, gen_crops=gen_crops
            )
            results.append(result)

        # Aggregate
        aggregate = self._aggregate_results(results)

        return BenchmarkResult(instance_results=results, aggregate=aggregate)

    def _aggregate_results(
        self, results: list[InstanceResult]
    ) -> dict[str, Any]:
        """Aggregate results across instances."""
        if not results:
            return {}

        aggregate: dict[str, Any] = {
            "num_instances": len(results),
            "per_dimension": {},
        }

        # Collect per-dimension stats
        dim_names = set()
        for r in results:
            dim_names.update(r.dimension_results.keys())

        for dim in sorted(dim_names):
            success_rates: list[float] = []
            confusion_rates: list[float] = []
            drift_rates: list[float] = []
            js_shifts: list[float] = []
            pattern_counts: dict[str, int] = {}

            for r in results:
                if dim not in r.dimension_results:
                    continue
                dr = r.dimension_results[dim]
                n = r.num_subjects
                if n > 0:
                    success_rates.append(float(dr.binary_indicators.success.sum()) / n)
                    confusion_rates.append(float(dr.binary_indicators.confused.sum()) / n)
                    drift_rates.append(float(dr.binary_indicators.drift.sum()) / n)
                js_shifts.append(dr.js_shift)

                pattern = dr.binary_indicators.image_pattern.value
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

            aggregate["per_dimension"][dim] = {
                "mean_success_rate": float(np.mean(success_rates)) if success_rates else 0.0,
                "mean_confusion_rate": float(np.mean(confusion_rates)) if confusion_rates else 0.0,
                "mean_drift_rate": float(np.mean(drift_rates)) if drift_rates else 0.0,
                "mean_js_shift": float(np.mean(js_shifts)) if js_shifts else 0.0,
                "pattern_distribution": pattern_counts,
            }

        return aggregate
