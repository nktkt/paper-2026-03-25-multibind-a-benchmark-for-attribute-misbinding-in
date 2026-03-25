"""Tests for MultiBind data schema."""

import pytest
import numpy as np

from multibind.data.schema import (
    BoundingBox,
    SubjectCrop,
    EntityIndexedPrompt,
    MultibindInstance,
)


class TestBoundingBox:
    def test_basic_properties(self):
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        assert bbox.width == 100
        assert bbox.height == 100
        assert bbox.area == 10000

    def test_zero_area(self):
        bbox = BoundingBox(x1=10, y1=20, x2=10, y2=20)
        assert bbox.area == 0

    def test_inverted_coords_give_zero_area(self):
        bbox = BoundingBox(x1=100, y1=100, x2=0, y2=0)
        assert bbox.area == 0

    def test_iou_identical(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        assert bbox.iou(bbox) == pytest.approx(1.0)

    def test_iou_no_overlap(self):
        a = BoundingBox(x1=0, y1=0, x2=50, y2=50)
        b = BoundingBox(x1=60, y1=60, x2=110, y2=110)
        assert a.iou(b) == pytest.approx(0.0)

    def test_iou_partial_overlap(self):
        a = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        b = BoundingBox(x1=50, y1=50, x2=150, y2=150)
        # Intersection: 50x50 = 2500
        # Union: 10000 + 10000 - 2500 = 17500
        expected = 2500 / 17500
        assert a.iou(b) == pytest.approx(expected, rel=1e-6)

    def test_iou_containment(self):
        outer = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        inner = BoundingBox(x1=25, y1=25, x2=75, y2=75)
        # Intersection = 50*50 = 2500
        # Union = 10000 + 2500 - 2500 = 10000
        expected = 2500 / 10000
        assert outer.iou(inner) == pytest.approx(expected, rel=1e-6)

    def test_iou_zero_area_boxes(self):
        a = BoundingBox(x1=0, y1=0, x2=0, y2=0)
        b = BoundingBox(x1=0, y1=0, x2=10, y2=10)
        assert a.iou(b) == pytest.approx(0.0)


class TestSubjectCrop:
    def test_creation(self):
        crop = SubjectCrop(
            subject_id=0,
            label="person_0",
            bbox=BoundingBox(x1=0, y1=0, x2=50, y2=50),
        )
        assert crop.subject_id == 0
        assert crop.label == "person_0"

    def test_optional_fields(self):
        crop = SubjectCrop(
            subject_id=1,
            bbox=BoundingBox(x1=0, y1=0, x2=50, y2=50),
            identity_descriptor="young woman",
            appearance_descriptor="red jacket",
            pose_descriptor="arms crossed",
            expression_descriptor="smiling",
        )
        assert crop.identity_descriptor == "young woman"
        assert crop.appearance_descriptor == "red jacket"
        assert crop.pose_descriptor == "arms crossed"
        assert crop.expression_descriptor == "smiling"


class TestEntityIndexedPrompt:
    def test_render_two_entities(self):
        prompt = EntityIndexedPrompt(
            text="A photo of {e0} and {e1}",
            entity_map={0: "a woman in red", 1: "a man in blue"},
        )
        rendered = prompt.render()
        assert rendered == "A photo of a woman in red and a man in blue"

    def test_render_three_entities(self):
        prompt = EntityIndexedPrompt(
            text="{e0}, {e1}, and {e2} standing together",
            entity_map={0: "Alice", 1: "Bob", 2: "Charlie"},
        )
        assert prompt.render() == "Alice, Bob, and Charlie standing together"


class TestMultibindInstance:
    def _make_instance(self, n=2):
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
            instance_id="test_001",
            image_path="/tmp/test.png",
            num_subjects=n,
            subjects=subjects,
            prompt=prompt,
        )

    def test_valid_instance(self):
        inst = self._make_instance(3)
        assert inst.num_subjects == 3
        assert len(inst.subjects) == 3
        assert inst.validate_subjects() is True

    def test_invalid_subject_count(self):
        inst = self._make_instance(2)
        inst.subjects = inst.subjects[:1]  # Remove one subject
        assert inst.validate_subjects() is False

    def test_invalid_subject_ids(self):
        inst = self._make_instance(2)
        inst.subjects[1].subject_id = 5  # Wrong ID
        assert inst.validate_subjects() is False

    def test_min_subjects_validation(self):
        """Instance must have at least 2 subjects."""
        with pytest.raises(Exception):
            MultibindInstance(
                instance_id="bad",
                image_path="/tmp/bad.png",
                num_subjects=1,
                subjects=[
                    SubjectCrop(
                        subject_id=0,
                        bbox=BoundingBox(x1=0, y1=0, x2=50, y2=50),
                    )
                ],
                prompt=EntityIndexedPrompt(text="{e0}", entity_map={0: "solo"}),
            )
