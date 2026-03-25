"""
MultiBind data schema.

A MultiBind instance represents a single benchmark sample consisting of:
- A ground-truth image containing N subjects
- Per-subject crops with segmentation masks and bounding boxes
- Canonicalized reference images for each subject
- An inpainted background (subjects removed)
- An entity-indexed prompt that maps attribute descriptions to subject indices

Each subject carries two kinds of attributes:
  - Edit attributes   : pose, expression (may differ between GT and generation)
  - Preserve attributes: identity, appearance (should be preserved)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def iou(self, other: BoundingBox) -> float:
        """Compute Intersection over Union with another bounding box."""
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)
        inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        union_area = self.area + other.area - inter_area
        if union_area <= 0:
            return 0.0
        return inter_area / union_area

    model_config = {"arbitrary_types_allowed": True}


class SubjectCrop(BaseModel):
    """
    A single subject extracted from a MultiBind image.

    Contains the cropped image, segmentation mask, bounding box,
    and attribute descriptors for both edit and preserve dimensions.
    """

    subject_id: int = Field(description="0-based index of this subject in the image.")
    label: str = Field(
        default="",
        description="Human-readable label (e.g. 'person_0', 'woman in red').",
    )
    bbox: BoundingBox

    # Raw pixel data stored as paths or numpy arrays (serialised externally)
    crop_image_path: Optional[str] = Field(
        default=None, description="Path to the cropped subject image."
    )
    mask_image_path: Optional[str] = Field(
        default=None, description="Path to the binary segmentation mask."
    )

    # Canonicalized reference (frontal/neutral version of the subject)
    canonical_ref_path: Optional[str] = Field(
        default=None,
        description="Path to the canonicalized reference image for this subject.",
    )

    # Attribute descriptors -------------------------------------------------
    # Preserve attributes (should remain unchanged after generation)
    identity_descriptor: Optional[str] = Field(
        default=None,
        description="Natural-language identity description (e.g. 'young woman with brown hair').",
    )
    appearance_descriptor: Optional[str] = Field(
        default=None,
        description="Clothing / accessory description (e.g. 'red jacket, blue jeans').",
    )

    # Edit attributes (may change per prompt)
    pose_descriptor: Optional[str] = Field(
        default=None, description="Desired pose (e.g. 'arms crossed, facing left')."
    )
    expression_descriptor: Optional[str] = Field(
        default=None, description="Desired expression (e.g. 'smiling', 'surprised')."
    )

    model_config = {"arbitrary_types_allowed": True}


class EntityIndexedPrompt(BaseModel):
    """
    A prompt with explicit entity-to-attribute bindings.

    Example:
      text = "A photo of {e0} and {e1} standing together"
      entity_map = {0: "a woman in a red dress smiling",
                    1: "a man in a blue suit looking serious"}

    Each key in entity_map corresponds to a subject_id.
    """

    text: str = Field(
        description="Prompt template with {eN} placeholders for each entity."
    )
    entity_map: dict[int, str] = Field(
        description="Mapping from subject_id to the attribute-rich entity description.",
    )

    def render(self) -> str:
        """Render the full prompt by substituting entity placeholders."""
        result = self.text
        for idx, desc in self.entity_map.items():
            result = result.replace(f"{{e{idx}}}", desc)
        return result


class MultibindInstance(BaseModel):
    """
    A complete MultiBind benchmark instance.

    Represents one ground-truth image with N subjects, plus all metadata
    needed for evaluation: crops, masks, canonicalized references,
    inpainted background, and the entity-indexed prompt.
    """

    instance_id: str = Field(description="Unique identifier for this instance.")
    image_path: str = Field(description="Path to the ground-truth image.")
    num_subjects: int = Field(ge=2, description="Number of subjects (N >= 2).")
    subjects: list[SubjectCrop] = Field(
        description="Per-subject crops with masks and attributes."
    )
    prompt: EntityIndexedPrompt = Field(
        description="Entity-indexed prompt for generation."
    )
    inpainted_background_path: Optional[str] = Field(
        default=None,
        description="Path to the background image with all subjects inpainted out.",
    )

    # Optional: generated image for evaluation
    generated_image_path: Optional[str] = Field(
        default=None, description="Path to the generated image to evaluate."
    )
    generated_subjects: Optional[list[SubjectCrop]] = Field(
        default=None,
        description="Subjects detected/segmented in the generated image.",
    )

    model_config = {"arbitrary_types_allowed": True}

    def validate_subjects(self) -> bool:
        """Check that the number of subjects matches num_subjects and IDs are valid."""
        if len(self.subjects) != self.num_subjects:
            return False
        ids = {s.subject_id for s in self.subjects}
        return ids == set(range(self.num_subjects))
