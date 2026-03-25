"""
MultiBind: A Benchmark for Attribute Misbinding in Text-to-Image Generation.

Unofficial implementation based on arXiv:2603.21937.

This package provides:
- Data schema and dataset utilities for MultiBind benchmark instances
- Evaluation specialists for face identity, appearance, pose, and expression
- Similarity matrix construction (S_gt, S_gen) and delta computation
- Binary indicator functions (Cons, Conf, Success, Confused, Drift, etc.)
- Image-level pattern detection (Swap, Dominance, Blending)
- JS divergence shift metric
- Holistic metrics (FID interface, CLIP-I, DINO, AES)
- Full benchmark runner and CLI
"""

__version__ = "0.1.0"

from multibind.config import (
    MultibindConfig,
    SpecialistConfig,
    ThresholdConfig,
    EvaluationConfig,
)
from multibind.data.schema import (
    BoundingBox,
    SubjectCrop,
    EntityIndexedPrompt,
    MultibindInstance,
)

__all__ = [
    "MultibindConfig",
    "SpecialistConfig",
    "ThresholdConfig",
    "EvaluationConfig",
    "BoundingBox",
    "SubjectCrop",
    "EntityIndexedPrompt",
    "MultibindInstance",
]
