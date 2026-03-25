"""
Data module for MultiBind benchmark.

Provides schema definitions, instance building utilities,
and PyTorch dataset/loader wrappers.
"""

from multibind.data.schema import (
    BoundingBox,
    SubjectCrop,
    EntityIndexedPrompt,
    MultibindInstance,
)
from multibind.data.instance_builder import InstanceBuilder
from multibind.data.dataset import MultibindDataset

__all__ = [
    "BoundingBox",
    "SubjectCrop",
    "EntityIndexedPrompt",
    "MultibindInstance",
    "InstanceBuilder",
    "MultibindDataset",
]
