"""
Instance builder for MultiBind.

Constructs MultibindInstance objects from raw images by:
1. Segmenting subjects (SAM or similar)
2. Extracting per-subject crops and masks
3. Canonicalizing reference images (frontal/neutral)
4. Inpainting the background (removing subjects)
5. Generating structured captions per subject
6. Building the entity-indexed prompt
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from multibind.data.schema import (
    BoundingBox,
    EntityIndexedPrompt,
    MultibindInstance,
    SubjectCrop,
)


# ---------------------------------------------------------------------------
# Pluggable backends (protocols)
# ---------------------------------------------------------------------------

@runtime_checkable
class SegmentationBackend(Protocol):
    """Protocol for a segmentation model that returns per-subject masks."""

    def segment(
        self, image: np.ndarray
    ) -> list[tuple[np.ndarray, BoundingBox]]:
        """Return list of (binary_mask_HW, bbox) for each detected subject."""
        ...


@runtime_checkable
class CanonicalizationBackend(Protocol):
    """Protocol for producing a canonical (frontal/neutral) reference from a crop."""

    def canonicalize(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return a canonicalized version of the subject crop."""
        ...


@runtime_checkable
class InpaintingBackend(Protocol):
    """Protocol for background inpainting (remove subjects)."""

    def inpaint(self, image: np.ndarray, combined_mask: np.ndarray) -> np.ndarray:
        """Return the image with masked regions filled in."""
        ...


@runtime_checkable
class CaptioningBackend(Protocol):
    """Protocol for generating structured captions per subject crop."""

    def caption(self, crop: np.ndarray) -> dict[str, str]:
        """
        Return a dict with keys:
          identity, appearance, pose, expression
        each mapping to a natural-language descriptor.
        """
        ...


# ---------------------------------------------------------------------------
# Simple / fallback backends
# ---------------------------------------------------------------------------

class SimpleBboxSegmentation:
    """
    Fallback segmentation that takes pre-defined bounding boxes
    and creates rectangular masks.  Useful for testing.
    """

    def __init__(self, bboxes: list[BoundingBox]) -> None:
        self.bboxes = bboxes

    def segment(
        self, image: np.ndarray
    ) -> list[tuple[np.ndarray, BoundingBox]]:
        h, w = image.shape[:2]
        results: list[tuple[np.ndarray, BoundingBox]] = []
        for bbox in self.bboxes:
            mask = np.zeros((h, w), dtype=np.uint8)
            x1, y1 = int(bbox.x1), int(bbox.y1)
            x2, y2 = int(bbox.x2), int(bbox.y2)
            mask[y1:y2, x1:x2] = 1
            results.append((mask, bbox))
        return results


class IdentityCanonicalization:
    """Fallback canonicalization: returns the crop unchanged."""

    def canonicalize(self, crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return crop.copy()


class SolidColorInpainting:
    """Fallback inpainting: fills masked regions with a solid color."""

    def __init__(self, fill_value: int = 128) -> None:
        self.fill_value = fill_value

    def inpaint(self, image: np.ndarray, combined_mask: np.ndarray) -> np.ndarray:
        result = image.copy()
        mask_bool = combined_mask.astype(bool)
        if result.ndim == 3:
            for c in range(result.shape[2]):
                result[:, :, c][mask_bool] = self.fill_value
        else:
            result[mask_bool] = self.fill_value
        return result


class DummyCaptioning:
    """Fallback captioning that returns placeholder descriptors."""

    def caption(self, crop: np.ndarray) -> dict[str, str]:
        return {
            "identity": "a person",
            "appearance": "casual clothing",
            "pose": "standing",
            "expression": "neutral",
        }


# ---------------------------------------------------------------------------
# InstanceBuilder
# ---------------------------------------------------------------------------

class InstanceBuilder:
    """
    Build MultibindInstance objects from source images.

    Orchestrates segmentation, canonicalization, inpainting, and captioning
    to produce a complete benchmark instance ready for evaluation.
    """

    def __init__(
        self,
        output_dir: str | Path,
        segmentation: Optional[SegmentationBackend] = None,
        canonicalization: Optional[CanonicalizationBackend] = None,
        inpainting: Optional[InpaintingBackend] = None,
        captioning: Optional[CaptioningBackend] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.segmentation = segmentation
        self.canonicalization = canonicalization or IdentityCanonicalization()
        self.inpainting = inpainting or SolidColorInpainting()
        self.captioning = captioning or DummyCaptioning()

    def _save_array_as_image(self, arr: np.ndarray, name: str) -> str:
        """Save a numpy array as a PNG image, return the path."""
        path = self.output_dir / f"{name}.png"
        if arr.ndim == 2:
            img = Image.fromarray((arr * 255).astype(np.uint8) if arr.max() <= 1 else arr.astype(np.uint8))
        else:
            img = Image.fromarray(arr.astype(np.uint8))
        img.save(str(path))
        return str(path)

    def _generate_instance_id(self, image_path: str) -> str:
        """Deterministic instance ID from image path."""
        digest = hashlib.sha256(image_path.encode()).hexdigest()[:12]
        return f"mb_{digest}"

    def build_from_image(
        self,
        image_path: str,
        bboxes: Optional[list[BoundingBox]] = None,
        prompt_template: Optional[str] = None,
    ) -> MultibindInstance:
        """
        Build a MultibindInstance from a source image.

        Parameters
        ----------
        image_path : str
            Path to the ground-truth image.
        bboxes : list[BoundingBox], optional
            Pre-defined bounding boxes. If None, uses the segmentation backend.
        prompt_template : str, optional
            Prompt template with {eN} placeholders.  Auto-generated if None.

        Returns
        -------
        MultibindInstance
        """
        image = np.array(Image.open(image_path).convert("RGB"))
        instance_id = self._generate_instance_id(image_path)

        # --- 1. Segmentation ---
        if bboxes is not None and self.segmentation is None:
            self.segmentation = SimpleBboxSegmentation(bboxes)

        if self.segmentation is None:
            raise ValueError(
                "No segmentation backend provided and no bboxes given. "
                "Supply either a SegmentationBackend or a list of BoundingBox."
            )

        segments = self.segmentation.segment(image)
        num_subjects = len(segments)
        if num_subjects < 2:
            raise ValueError(
                f"MultiBind requires >= 2 subjects, but segmentation found {num_subjects}."
            )

        # --- 2. Extract crops, masks, canonicalize, caption ---
        subjects: list[SubjectCrop] = []
        combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)

        for idx, (mask, bbox) in enumerate(segments):
            combined_mask = np.maximum(combined_mask, mask)

            # Crop the subject region
            x1, y1 = int(bbox.x1), int(bbox.y1)
            x2, y2 = int(bbox.x2), int(bbox.y2)
            crop = image[y1:y2, x1:x2].copy()
            crop_mask = mask[y1:y2, x1:x2].copy()

            # Save crop and mask
            crop_path = self._save_array_as_image(crop, f"{instance_id}_crop_{idx}")
            mask_path = self._save_array_as_image(crop_mask, f"{instance_id}_mask_{idx}")

            # Canonicalize
            canonical = self.canonicalization.canonicalize(crop, crop_mask)
            canonical_path = self._save_array_as_image(
                canonical, f"{instance_id}_canonical_{idx}"
            )

            # Caption
            captions = self.captioning.caption(crop)

            subjects.append(
                SubjectCrop(
                    subject_id=idx,
                    label=f"subject_{idx}",
                    bbox=bbox,
                    crop_image_path=crop_path,
                    mask_image_path=mask_path,
                    canonical_ref_path=canonical_path,
                    identity_descriptor=captions.get("identity"),
                    appearance_descriptor=captions.get("appearance"),
                    pose_descriptor=captions.get("pose"),
                    expression_descriptor=captions.get("expression"),
                )
            )

        # --- 3. Background inpainting ---
        bg = self.inpainting.inpaint(image, combined_mask)
        bg_path = self._save_array_as_image(bg, f"{instance_id}_background")

        # --- 4. Entity-indexed prompt ---
        if prompt_template is None:
            entity_refs = " and ".join(f"{{e{i}}}" for i in range(num_subjects))
            prompt_template = f"A photo of {entity_refs}"

        entity_map: dict[int, str] = {}
        for s in subjects:
            parts: list[str] = []
            if s.identity_descriptor:
                parts.append(s.identity_descriptor)
            if s.appearance_descriptor:
                parts.append(f"wearing {s.appearance_descriptor}")
            if s.pose_descriptor:
                parts.append(s.pose_descriptor)
            if s.expression_descriptor:
                parts.append(f"looking {s.expression_descriptor}")
            entity_map[s.subject_id] = ", ".join(parts) if parts else f"person {s.subject_id}"

        prompt = EntityIndexedPrompt(text=prompt_template, entity_map=entity_map)

        return MultibindInstance(
            instance_id=instance_id,
            image_path=image_path,
            num_subjects=num_subjects,
            subjects=subjects,
            prompt=prompt,
            inpainted_background_path=bg_path,
        )

    def build_synthetic(
        self,
        num_subjects: int = 2,
        image_size: tuple[int, int] = (512, 512),
        seed: int = 42,
    ) -> MultibindInstance:
        """
        Build a synthetic MultibindInstance for testing.

        Creates a random image with coloured rectangular subjects.
        """
        rng = np.random.RandomState(seed)
        h, w = image_size
        image = rng.randint(0, 255, (h, w, 3), dtype=np.uint8)

        instance_id = f"mb_synthetic_{seed}_{num_subjects}"

        # Place subjects in non-overlapping horizontal bands
        band_h = h // num_subjects
        subjects: list[SubjectCrop] = []
        combined_mask = np.zeros((h, w), dtype=np.uint8)

        for idx in range(num_subjects):
            y1 = idx * band_h + band_h // 4
            y2 = (idx + 1) * band_h - band_h // 4
            x1 = w // 4
            x2 = 3 * w // 4
            bbox = BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))

            # Paint subject with a distinct colour
            colour = rng.randint(0, 255, 3)
            image[y1:y2, x1:x2] = colour

            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y1:y2, x1:x2] = 1
            combined_mask = np.maximum(combined_mask, mask)

            crop = image[y1:y2, x1:x2].copy()
            crop_path = self._save_array_as_image(crop, f"{instance_id}_crop_{idx}")
            mask_path = self._save_array_as_image(mask, f"{instance_id}_mask_{idx}")
            canonical_path = self._save_array_as_image(crop, f"{instance_id}_canonical_{idx}")

            subjects.append(
                SubjectCrop(
                    subject_id=idx,
                    label=f"subject_{idx}",
                    bbox=bbox,
                    crop_image_path=crop_path,
                    mask_image_path=mask_path,
                    canonical_ref_path=canonical_path,
                    identity_descriptor=f"person {idx}",
                    appearance_descriptor=f"outfit {idx}",
                    pose_descriptor="standing",
                    expression_descriptor="neutral",
                )
            )

        # Save ground truth image
        img_path = self._save_array_as_image(image, f"{instance_id}_gt")

        # Inpaint background
        bg = self.inpainting.inpaint(image, combined_mask)
        bg_path = self._save_array_as_image(bg, f"{instance_id}_background")

        # Build prompt
        entity_refs = " and ".join(f"{{e{i}}}" for i in range(num_subjects))
        prompt_template = f"A photo of {entity_refs}"
        entity_map = {
            s.subject_id: f"person {s.subject_id} wearing outfit {s.subject_id}"
            for s in subjects
        }
        prompt = EntityIndexedPrompt(text=prompt_template, entity_map=entity_map)

        return MultibindInstance(
            instance_id=instance_id,
            image_path=img_path,
            num_subjects=num_subjects,
            subjects=subjects,
            prompt=prompt,
            inpainted_background_path=bg_path,
        )
