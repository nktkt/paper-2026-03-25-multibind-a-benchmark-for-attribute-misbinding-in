# MultiBind Implementation Plan

## Overview

This document describes the implementation plan for the MultiBind benchmark
(arXiv:2603.21937), an evaluation framework for attribute misbinding in
text-to-image generation.

## Architecture

### Data Pipeline

1. **Schema** (`data/schema.py`): Pydantic models for MultiBind instances,
   subject crops, bounding boxes, and entity-indexed prompts.

2. **Instance Builder** (`data/instance_builder.py`): Constructs benchmark
   instances from source images via pluggable backends for segmentation,
   canonicalization, inpainting, and captioning.

3. **Dataset** (`data/dataset.py`): PyTorch Dataset wrapper with JSON
   serialisation and DataLoader creation.

### Evaluation Pipeline

The evaluation follows the paper's formulation:

1. **Subject Matching** (`evaluation/matching.py`):
   - Match generated subjects to GT slots using IoU (bbox or mask).
   - Hungarian algorithm for optimal 1-to-1 assignment.

2. **Dimension Specialists** (`evaluation/specialists.py`):
   - Face identity: ArcFace cosine similarity
   - Appearance: DINO/CLIP feature cosine similarity
   - Pose: 1 - normalised keypoint distance
   - Expression: expression embedding cosine similarity
   - All specialists have fallback modes for testing without models.

3. **Similarity Matrices** (`evaluation/similarity.py`):
   - Build S_gt (GT self-similarity) and S_gen (gen-to-GT cross-similarity)
   - Compute baseline-corrected delta = S_gen - S_gt

4. **Binary Indicators** (`evaluation/binary_indicators.py`):
   - Per-cell: Cons (diagonal consistency), Conf (off-diagonal confusion)
   - Per-subject: Success, Confused, Inconsistent, Drift
   - Per-image: Perfect, Swap, Dominance, Blending

5. **JS Divergence** (`evaluation/js_divergence.py`):
   - Row-wise softmax of similarity matrices
   - Per-row Jensen-Shannon divergence
   - Average shift metric

6. **Holistic Metrics** (`evaluation/holistic.py`):
   - FID between real and generated feature distributions
   - CLIP-I and DINO image-image similarity
   - Aesthetic score (AES)

7. **Benchmark Runner** (`evaluation/benchmark.py`):
   - Orchestrates the full pipeline for single instances and batches
   - Aggregates results across instances and dimensions

### CLI

Command-line interface (`cli.py`) with commands:
- `evaluate`: Run full benchmark
- `build`: Build instances from images
- `report`: Generate human-readable report
- `info`: Show configuration

## Equation Reference

| Equation | Description | Location |
|----------|-------------|----------|
| Eq 1     | S_gt, S_gen matrices | `similarity.py` |
| Eq 2     | Delta = S_gen - S_gt | `similarity.py` |
| Eq 3     | Cons indicator | `binary_indicators.py` |
| Eq 4     | Conf indicator | `binary_indicators.py` |
| Eq 5     | Confused outcome | `binary_indicators.py` |
| Eq 6     | Inconsistent outcome | `binary_indicators.py` |
| Eq 7     | Success outcome | `binary_indicators.py` |
| Eq 8     | Drift outcome | `binary_indicators.py` |
| Eq 9-11  | Assignment matrix M, row/col degrees | `binary_indicators.py` |
| Eq 12    | Swap pattern | `binary_indicators.py` |
| Eq 13    | Dominance pattern | `binary_indicators.py` |
| Eq 14    | Blending pattern | `binary_indicators.py` |
| Eq 15    | Row-wise softmax | `js_divergence.py` |
| Eq 16    | JS divergence shift | `js_divergence.py` |

## Dependencies

- Core: torch, numpy, pydantic, scipy, Pillow, click, rich
- Specialists (optional): insightface, onnxruntime, transformers, open-clip-torch
- Dev: pytest, pytest-cov
