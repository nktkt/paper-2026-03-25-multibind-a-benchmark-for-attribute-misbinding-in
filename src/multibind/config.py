"""
Configuration for MultiBind benchmark.

Defines specialist configs, thresholds for binary indicators,
and top-level evaluation configuration.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class AttributeDimension(str, Enum):
    """The four attribute dimensions evaluated by MultiBind."""

    FACE_IDENTITY = "face_identity"
    APPEARANCE = "appearance"
    POSE = "pose"
    EXPRESSION = "expression"


class SpecialistConfig(BaseModel):
    """Configuration for a single dimension specialist."""

    dimension: AttributeDimension
    model_name: str = Field(
        description="Model identifier (e.g. 'arcface_r100', 'dinov2_vitl14')"
    )
    device: str = "cpu"
    batch_size: int = 16
    use_fallback: bool = Field(
        default=False,
        description="If True, use a synthetic/random embedding fallback when the real model is unavailable.",
    )


class ThresholdConfig(BaseModel):
    """
    Thresholds for binarising the delta matrix into Cons / Conf indicators.

    Eq 3: Cons[i,j] = 1 iff j==i AND Delta[i,i] >= thresh_cons
    Eq 4: Conf[i,j] = 1 iff j!=i AND Delta[i,j] >= thresh_conf
    """

    thresh_cons: float = Field(
        default=0.0,
        description="Threshold for consistency (diagonal). Delta[i,i] >= thresh_cons => Cons[i,i]=1.",
    )
    thresh_conf: float = Field(
        default=0.0,
        description="Threshold for confusion (off-diagonal). Delta[i,j] >= thresh_conf => Conf[i,j]=1.",
    )


class EvaluationConfig(BaseModel):
    """Top-level evaluation configuration."""

    specialists: dict[AttributeDimension, SpecialistConfig] = Field(
        default_factory=lambda: {
            AttributeDimension.FACE_IDENTITY: SpecialistConfig(
                dimension=AttributeDimension.FACE_IDENTITY,
                model_name="arcface_r100",
                use_fallback=True,
            ),
            AttributeDimension.APPEARANCE: SpecialistConfig(
                dimension=AttributeDimension.APPEARANCE,
                model_name="dinov2_vitl14",
                use_fallback=True,
            ),
            AttributeDimension.POSE: SpecialistConfig(
                dimension=AttributeDimension.POSE,
                model_name="dwpose",
                use_fallback=True,
            ),
            AttributeDimension.EXPRESSION: SpecialistConfig(
                dimension=AttributeDimension.EXPRESSION,
                model_name="hsemotion",
                use_fallback=True,
            ),
        }
    )
    thresholds: dict[AttributeDimension, ThresholdConfig] = Field(
        default_factory=lambda: {
            dim: ThresholdConfig() for dim in AttributeDimension
        }
    )
    iou_match_threshold: float = Field(
        default=0.3,
        description="Minimum IoU for matching generated subjects to GT slots.",
    )
    device: str = "cpu"


class MultibindConfig(BaseModel):
    """Full MultiBind benchmark configuration."""

    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    output_dir: str = "./multibind_results"
    seed: int = 42
    num_workers: int = 4

    # Data pipeline settings
    segmentation_model: str = "sam_vit_h"
    inpainting_model: str = "stable_diffusion_inpaint"
    captioning_model: str = "blip2"
