"""
Evaluation module for MultiBind benchmark.

Implements the full evaluation pipeline:
- Subject matching (IoU-based)
- Dimension specialists (face identity, appearance, pose, expression)
- Similarity matrices S_gt, S_gen and delta
- Binary indicators (Cons, Conf, Subject outcomes, Image patterns)
- JS divergence shift
- Holistic metrics (FID, CLIP-I, DINO, AES)
- Benchmark runner
"""

from multibind.evaluation.matching import match_subjects, MatchResult
from multibind.evaluation.similarity import (
    build_similarity_matrix,
    compute_delta_matrix,
    SimilarityMatrices,
)
from multibind.evaluation.binary_indicators import (
    compute_cons,
    compute_conf,
    compute_subject_outcomes,
    compute_image_patterns,
    SubjectOutcome,
    ImagePattern,
)
from multibind.evaluation.js_divergence import (
    row_softmax,
    js_divergence_per_row,
    js_divergence_shift,
)
from multibind.evaluation.holistic import HolisticMetrics, compute_holistic_metrics

__all__ = [
    "match_subjects",
    "MatchResult",
    "build_similarity_matrix",
    "compute_delta_matrix",
    "SimilarityMatrices",
    "compute_cons",
    "compute_conf",
    "compute_subject_outcomes",
    "compute_image_patterns",
    "SubjectOutcome",
    "ImagePattern",
    "row_softmax",
    "js_divergence_per_row",
    "js_divergence_shift",
    "HolisticMetrics",
    "compute_holistic_metrics",
]
