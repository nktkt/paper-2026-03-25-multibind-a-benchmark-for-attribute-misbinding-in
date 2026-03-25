"""
PyTorch Dataset and DataLoader for MultiBind instances.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    raise ImportError("PyTorch is required. Install with: pip install torch")

from multibind.data.schema import (
    BoundingBox,
    EntityIndexedPrompt,
    MultibindInstance,
    SubjectCrop,
)


class MultibindDataset(Dataset):
    """
    PyTorch Dataset for MultiBind benchmark instances.

    Loads MultibindInstance objects from a directory of JSON files,
    each describing one benchmark instance.  Optionally loads the
    associated images as tensors.

    Directory layout expected:
        root/
            instance_001.json
            instance_002.json
            ...
            images/
                <referenced image files>
    """

    def __init__(
        self,
        root: str | Path,
        load_images: bool = False,
        transform: Optional[Any] = None,
        instances: Optional[list[MultibindInstance]] = None,
    ) -> None:
        """
        Parameters
        ----------
        root : str or Path
            Root directory containing instance JSON files.
        load_images : bool
            If True, load images as numpy arrays in __getitem__.
        transform : callable, optional
            Transform applied to loaded images.
        instances : list[MultibindInstance], optional
            Pre-built instances (bypass JSON loading).
        """
        self.root = Path(root)
        self.load_images = load_images
        self.transform = transform

        if instances is not None:
            self.instances = instances
        else:
            self.instances = self._load_instances()

    def _load_instances(self) -> list[MultibindInstance]:
        """Load MultibindInstance objects from JSON files in root."""
        instances: list[MultibindInstance] = []
        if not self.root.exists():
            return instances

        json_files = sorted(self.root.glob("*.json"))
        for jf in json_files:
            with open(jf) as f:
                data = json.load(f)
            try:
                inst = MultibindInstance(**data)
                instances.append(inst)
            except Exception:
                # Skip malformed instance files
                continue
        return instances

    def __len__(self) -> int:
        return len(self.instances)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        instance = self.instances[idx]
        item: dict[str, Any] = {
            "instance_id": instance.instance_id,
            "instance": instance,
            "prompt": instance.prompt.render(),
            "num_subjects": instance.num_subjects,
        }

        if self.load_images:
            # Load ground truth image
            gt_img = self._load_image(instance.image_path)
            item["gt_image"] = gt_img

            # Load subject crops
            crops = []
            for subj in instance.subjects:
                if subj.crop_image_path:
                    crops.append(self._load_image(subj.crop_image_path))
                else:
                    crops.append(None)
            item["gt_crops"] = crops

            # Load generated image if available
            if instance.generated_image_path:
                item["gen_image"] = self._load_image(instance.generated_image_path)

            # Load generated crops if available
            if instance.generated_subjects:
                gen_crops = []
                for subj in instance.generated_subjects:
                    if subj.crop_image_path:
                        gen_crops.append(self._load_image(subj.crop_image_path))
                    else:
                        gen_crops.append(None)
                item["gen_crops"] = gen_crops

        if self.transform is not None:
            item = self.transform(item)

        return item

    def _load_image(self, path: str) -> np.ndarray:
        """Load an image as an RGB numpy array."""
        return np.array(Image.open(path).convert("RGB"))

    def save_instances(self, output_dir: Optional[str | Path] = None) -> None:
        """Serialize all instances as JSON files."""
        out = Path(output_dir) if output_dir else self.root
        out.mkdir(parents=True, exist_ok=True)
        for inst in self.instances:
            path = out / f"{inst.instance_id}.json"
            with open(path, "w") as f:
                f.write(inst.model_dump_json(indent=2))


def create_dataloader(
    dataset: MultibindDataset,
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    """
    Create a DataLoader for a MultibindDataset.

    Since instances contain variable-size data, batch_size > 1 requires
    a custom collate_fn; the default keeps batch_size=1.
    """

    def collate_fn(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Return list of dicts (no stacking) since subjects vary per instance
        return batch

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
