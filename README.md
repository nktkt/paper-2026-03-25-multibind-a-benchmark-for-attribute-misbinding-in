# MultiBind

**Unofficial implementation** of the MultiBind benchmark for attribute misbinding in text-to-image generation, based on the paper [MultiBind: A Benchmark for Attribute Misbinding in Text-to-Image Generation](https://arxiv.org/abs/2603.21937).

This is a research re-implementation and is not affiliated with or endorsed by the original authors.

## Overview

MultiBind evaluates how well text-to-image models bind attributes to the correct subjects when generating images with multiple entities. The benchmark detects four failure modes:

- **Success**: The generated subject preserves the correct attributes.
- **Confusion**: A generated subject takes on attributes from the wrong GT subject.
- **Drift**: A generated subject loses its attributes without gaining another's.
- **Image-level patterns**: Swap (clean exchange), Dominance (one GT dominates all), Blending (attributes merged).

## Architecture

```
src/multibind/
  config.py              - Configuration (specialists, thresholds)
  data/
    schema.py            - Data schema (MultibindInstance, SubjectCrop, etc.)
    instance_builder.py  - Build instances from images
    dataset.py           - PyTorch Dataset + DataLoader
  evaluation/
    matching.py          - IoU-based subject matching (gen -> GT)
    specialists.py       - Dimension specialists (face ID, appearance, pose, expression)
    similarity.py        - S_gt, S_gen, Delta matrix computation (Eq 1-2)
    binary_indicators.py - Cons, Conf, Subject/Image patterns (Eq 3-14)
    js_divergence.py     - JS divergence shift metric (Eq 15-16)
    holistic.py          - FID, CLIP-I, DINO, AES
    benchmark.py         - Full benchmark runner
  cli.py                 - Command-line interface
```

## Installation

```bash
pip install -e .

# With specialist model support:
pip install -e ".[specialists]"

# Development:
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from multibind.config import MultibindConfig
from multibind.evaluation.benchmark import MultibindBenchmark
from multibind.data.schema import (
    BoundingBox, SubjectCrop, EntityIndexedPrompt, MultibindInstance
)

# Create an instance
subjects = [
    SubjectCrop(subject_id=0, bbox=BoundingBox(x1=0, y1=0, x2=100, y2=100)),
    SubjectCrop(subject_id=1, bbox=BoundingBox(x1=200, y1=0, x2=300, y2=100)),
]
instance = MultibindInstance(
    instance_id="example",
    image_path="/path/to/image.png",
    num_subjects=2,
    subjects=subjects,
    prompt=EntityIndexedPrompt(
        text="A photo of {e0} and {e1}",
        entity_map={0: "a woman in red", 1: "a man in blue"},
    ),
)

# Evaluate with synthetic crops (for demo)
benchmark = MultibindBenchmark(MultibindConfig())
rng = np.random.RandomState(42)
gt_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]
gen_crops = [rng.randint(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(2)]

result = benchmark.evaluate_instance(instance, gt_crops=gt_crops, gen_crops=gen_crops)
print(result.to_dict())
```

## CLI

```bash
# Evaluate instances
multibind evaluate -i ./instances/ -o ./results/results.json

# Show configuration
multibind info

# Generate report
multibind report -r ./results/results.json
```

## Key Equations

**Similarity matrices** (Eq 1):
```
S_gt[i,j]  = sim(f_i^gt, f_j^gt)
S_gen[i,j] = sim(f_i^gen, f_j^gt)
Delta[i,j] = S_gen[i,j] - S_gt[i,j]
```

**Binary indicators** (Eq 3-4):
```
Cons[i,j] = 1  if j==i AND Delta[i,i] >= thresh_cons
Conf[i,j] = 1  if j!=i AND Delta[i,j] >= thresh_conf
```

**Subject outcomes** (Eq 5-8):
```
Confused_i     = OR_{j!=i} Conf[i,j]
Inconsistent_i = NOT Cons[i,i]
Success_i      = Cons[i,i] AND NOT Confused_i
Drift_i        = Inconsistent_i AND NOT Confused_i
```

**JS divergence shift** (Eq 15-16):
```
q_x(i,j) = softmax(S_x[i,:])_j
JS_shift = (1/|I|) * sum_i JS(q_gt(i,:) || q_gen(i,:))
```

## Running Tests

```bash
pytest tests/ -v
```

## Demo

```bash
python examples/demo.py
```

## License

MIT

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@article{multibind2026,
  title={MultiBind: A Benchmark for Attribute Misbinding in Text-to-Image Generation},
  author={...},
  journal={arXiv preprint arXiv:2603.21937},
  year={2026}
}
```
