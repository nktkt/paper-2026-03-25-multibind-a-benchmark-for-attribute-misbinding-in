#!/usr/bin/env python3
"""
End-to-end MultiBind demo with synthetic data.

Demonstrates the full pipeline:
1. Build synthetic MultiBind instances
2. Simulate generated images (with controlled misbinding)
3. Run the full evaluation
4. Print per-dimension results

No external models required -- uses fallback specialists.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from multibind.config import MultibindConfig
from multibind.data.instance_builder import InstanceBuilder
from multibind.data.schema import BoundingBox, SubjectCrop, EntityIndexedPrompt, MultibindInstance
from multibind.evaluation.benchmark import MultibindBenchmark
from multibind.evaluation.similarity import compute_all_similarity_matrices
from multibind.evaluation.binary_indicators import compute_all_binary_indicators
from multibind.evaluation.js_divergence import js_divergence_shift, js_divergence_per_row, row_softmax
from multibind.evaluation.specialists import cosine_similarity_matrix


def demo_synthetic_instance():
    """Build and evaluate a synthetic instance."""
    print("=" * 70)
    print("MultiBind Demo: Synthetic Instance Evaluation")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmpdir:
        # --- Step 1: Build synthetic instance ---
        print("\n[1] Building synthetic instance with 3 subjects...")
        builder = InstanceBuilder(output_dir=tmpdir)
        instance = builder.build_synthetic(num_subjects=3, seed=42)
        print(f"    Instance ID: {instance.instance_id}")
        print(f"    Num subjects: {instance.num_subjects}")
        print(f"    Prompt: {instance.prompt.render()}")

        # --- Step 2: Create GT and generated crops ---
        print("\n[2] Creating GT and generated crops...")
        rng = np.random.RandomState(42)
        n = instance.num_subjects

        # GT crops: distinct colours per subject
        gt_crops = []
        for i in range(n):
            crop = np.zeros((64, 64, 3), dtype=np.uint8)
            crop[:, :, i % 3] = 200 + i * 20  # Different colour per subject
            crop += rng.randint(0, 30, (64, 64, 3), dtype=np.uint8)
            gt_crops.append(crop)

        # --- Scenario A: Perfect generation (gen == gt) ---
        print("\n[3a] Scenario A: Perfect generation...")
        gen_crops_perfect = [c.copy() for c in gt_crops]

        config = MultibindConfig()
        benchmark = MultibindBenchmark(config)
        result_perfect = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops_perfect
        )

        print("    Per-dimension results:")
        for dim_name, dim_result in result_perfect.dimension_results.items():
            outcomes = [o.value for o in dim_result.binary_indicators.subject_outcomes]
            print(f"      {dim_name:20s}: pattern={dim_result.binary_indicators.image_pattern.value:10s}  "
                  f"JS_shift={dim_result.js_shift:.6f}  outcomes={outcomes}")

        # --- Scenario B: Swapped generation ---
        print("\n[3b] Scenario B: Subjects 0 and 1 swapped...")
        gen_crops_swap = [gt_crops[1].copy(), gt_crops[0].copy(), gt_crops[2].copy()]

        result_swap = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops_swap
        )

        print("    Per-dimension results:")
        for dim_name, dim_result in result_swap.dimension_results.items():
            outcomes = [o.value for o in dim_result.binary_indicators.subject_outcomes]
            print(f"      {dim_name:20s}: pattern={dim_result.binary_indicators.image_pattern.value:10s}  "
                  f"JS_shift={dim_result.js_shift:.6f}  outcomes={outcomes}")

        # --- Scenario C: Noisy generation ---
        print("\n[3c] Scenario C: Noisy generation (moderate perturbation)...")
        gen_crops_noisy = []
        for crop in gt_crops:
            noise = rng.randint(-40, 40, crop.shape)
            noisy = np.clip(crop.astype(int) + noise, 0, 255).astype(np.uint8)
            gen_crops_noisy.append(noisy)

        result_noisy = benchmark.evaluate_instance(
            instance, gt_crops=gt_crops, gen_crops=gen_crops_noisy
        )

        print("    Per-dimension results:")
        for dim_name, dim_result in result_noisy.dimension_results.items():
            outcomes = [o.value for o in dim_result.binary_indicators.subject_outcomes]
            print(f"      {dim_name:20s}: pattern={dim_result.binary_indicators.image_pattern.value:10s}  "
                  f"JS_shift={dim_result.js_shift:.6f}  outcomes={outcomes}")


def demo_matrix_computation():
    """Demonstrate direct matrix computation with known embeddings."""
    print("\n" + "=" * 70)
    print("MultiBind Demo: Direct Matrix Computation")
    print("=" * 70)

    # 2 subjects with orthogonal embeddings
    gt_emb = np.array([[1.0, 0.0], [0.0, 1.0]])

    # Scenario 1: Perfect generation
    print("\n[Scenario 1] Perfect generation (gen == gt):")
    gen_emb_perfect = gt_emb.copy()
    mats = compute_all_similarity_matrices(gt_emb, gen_emb_perfect, dimension_name="identity")
    print(f"  S_gt:\n{mats.S_gt}")
    print(f"  S_gen:\n{mats.S_gen}")
    print(f"  Delta:\n{mats.delta}")
    bi = compute_all_binary_indicators(mats.delta, thresh_cons=0.0, thresh_conf=0.0)
    print(f"  Pattern: {bi.image_pattern.value}")
    print(f"  Outcomes: {[o.value for o in bi.subject_outcomes]}")

    # Scenario 2: Swapped embeddings
    print("\n[Scenario 2] Swapped generation (gen[0] <-> gen[1]):")
    gen_emb_swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    mats = compute_all_similarity_matrices(gt_emb, gen_emb_swap, dimension_name="identity")
    print(f"  S_gt:\n{mats.S_gt}")
    print(f"  S_gen:\n{mats.S_gen}")
    print(f"  Delta:\n{mats.delta}")
    bi = compute_all_binary_indicators(mats.delta, thresh_cons=0.0, thresh_conf=0.0)
    print(f"  Pattern: {bi.image_pattern.value}")
    print(f"  Outcomes: {[o.value for o in bi.subject_outcomes]}")
    js = js_divergence_shift(mats.S_gt, mats.S_gen)
    print(f"  JS divergence shift: {js:.6f}")

    # Scenario 3: Dominance (both gen subjects look like GT 0)
    print("\n[Scenario 3] Dominance (both gen look like GT subject 0):")
    gen_emb_dom = np.array([[1.0, 0.0], [0.9, 0.1]])
    gen_emb_dom[1] = gen_emb_dom[1] / np.linalg.norm(gen_emb_dom[1])
    mats = compute_all_similarity_matrices(gt_emb, gen_emb_dom, dimension_name="identity")
    print(f"  S_gt:\n{mats.S_gt}")
    print(f"  S_gen:\n{mats.S_gen}")
    print(f"  Delta:\n{mats.delta}")
    bi = compute_all_binary_indicators(mats.delta, thresh_cons=-0.1, thresh_conf=-0.1)
    print(f"  Pattern: {bi.image_pattern.value}")
    print(f"  Outcomes: {[o.value for o in bi.subject_outcomes]}")

    # Scenario 4: JS divergence illustration
    print("\n[Scenario 4] JS divergence comparison:")
    S_gt = np.array([[0.9, 0.1], [0.1, 0.9]])
    for label, S_gen in [
        ("identical", S_gt.copy()),
        ("slight shift", np.array([[0.8, 0.2], [0.2, 0.8]])),
        ("swapped", np.array([[0.1, 0.9], [0.9, 0.1]])),
    ]:
        js = js_divergence_shift(S_gt, S_gen)
        per_row = js_divergence_per_row(S_gt, S_gen)
        print(f"  {label:15s}: JS_shift={js:.6f}  per_row={per_row.tolist()}")


def demo_batch_evaluation():
    """Demonstrate batch evaluation."""
    print("\n" + "=" * 70)
    print("MultiBind Demo: Batch Evaluation")
    print("=" * 70)

    config = MultibindConfig()
    benchmark = MultibindBenchmark(config)
    rng = np.random.RandomState(42)

    instances = []
    gt_crops_list = []
    gen_crops_list = []

    for i in range(5):
        n = 2 + (i % 2)  # Alternate between 2 and 3 subjects
        subjects = [
            SubjectCrop(
                subject_id=j,
                label=f"subject_{j}",
                bbox=BoundingBox(x1=j * 100, y1=0, x2=(j + 1) * 100, y2=100),
            )
            for j in range(n)
        ]
        prompt = EntityIndexedPrompt(
            text=" and ".join(f"{{e{j}}}" for j in range(n)),
            entity_map={j: f"person {j}" for j in range(n)},
        )
        inst = MultibindInstance(
            instance_id=f"demo_{i}",
            image_path="/tmp/dummy.png",
            num_subjects=n,
            subjects=subjects,
            prompt=prompt,
        )
        instances.append(inst)

        gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(n)]
        gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(n)]
        gt_crops_list.append(gt_crops)
        gen_crops_list.append(gen_crops)

    result = benchmark.evaluate_batch(instances, gt_crops_list, gen_crops_list)

    print(f"\nEvaluated {len(result.instance_results)} instances")
    print("\nAggregate results:")
    for dim, stats in result.aggregate.get("per_dimension", {}).items():
        print(f"  {dim}:")
        print(f"    Success rate:   {stats['mean_success_rate']:.4f}")
        print(f"    Confusion rate: {stats['mean_confusion_rate']:.4f}")
        print(f"    Drift rate:     {stats['mean_drift_rate']:.4f}")
        print(f"    JS shift:       {stats['mean_js_shift']:.6f}")
        print(f"    Patterns:       {stats['pattern_distribution']}")


if __name__ == "__main__":
    demo_synthetic_instance()
    demo_matrix_computation()
    demo_batch_evaluation()
    print("\n" + "=" * 70)
    print("Demo complete.")
    print("=" * 70)
