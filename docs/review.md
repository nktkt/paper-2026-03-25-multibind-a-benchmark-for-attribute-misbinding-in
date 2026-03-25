# Implementation Review Notes

## Correctness

### Equations Verified

- **Eq 1-2 (Similarity/Delta)**: Verified with hand-crafted orthogonal
  embeddings. S_gt for unit vectors is identity; delta is exactly zero when
  gen == gt. Off-diagonal confusion and diagonal consistency loss produce
  the expected signs. See `tests/test_similarity.py`.

- **Eq 3-4 (Cons/Conf)**: Verified with explicit delta matrices.
  Cons is always zero off-diagonal. Conf is always zero on diagonal.
  Threshold boundary (>=) is tested. See `tests/test_binary_indicators.py`.

- **Eq 5-8 (Subject outcomes)**: Verified all four outcome combinations:
  Success (consistent, not confused), Confused (has off-diagonal conf),
  Drift (inconsistent, not confused), and the mixed case (confused AND
  inconsistent => classified as Confused). See `tests/test_binary_indicators.py`.

- **Eq 9-14 (Image patterns)**: Verified Perfect, Swap (2x2 and 3x3 cyclic),
  Dominance (all gen point to one GT), Blending (one gen maps to multiple GT),
  and Other. See `tests/test_binary_indicators.py`.

- **Eq 15-16 (JS divergence)**: Verified softmax normalisation, KL/JS
  properties (non-negativity, symmetry, boundedness), zero shift for
  identical matrices, positive shift for different matrices, and per-row
  decomposition. See `tests/test_js_divergence.py`.

### Edge Cases

- Single subject (N=1): Delta is 1x1, only diagonal exists.
- Empty inputs: Matching returns empty results gracefully.
- Zero-area bounding boxes: IoU returns 0.
- Numerical stability: Softmax uses max-subtraction trick.

## Potential Issues

1. **Threshold sensitivity**: Binary indicators are sensitive to threshold
   values. The default of 0.0 may be too permissive or restrictive depending
   on the specialist. Users should tune per dimension.

2. **Fallback specialists**: The pseudo-embeddings do not capture real
   semantic attributes. Results using fallback mode should not be compared
   with results from real models.

3. **Pose specialist similarity**: The pose specialist overrides
   `compute_similarity_from_embeddings` to use keypoint distance instead
   of cosine similarity. This is correct per the paper but differs from the
   other three specialists.

4. **FID with small sample sizes**: FID requires sufficient samples for
   stable covariance estimation. The implementation will compute it with
   N >= 2 but results may be unreliable for small N.

## Test Coverage

| Module | Tests | Status |
|--------|-------|--------|
| `schema.py` | BoundingBox, SubjectCrop, EntityIndexedPrompt, MultibindInstance | Complete |
| `matching.py` | IoU matrix, mask IoU, Hungarian matching | Complete |
| `similarity.py` | Cosine sim, S_gt/S_gen/delta construction | Complete |
| `binary_indicators.py` | Cons, Conf, all outcomes, all patterns | Complete |
| `js_divergence.py` | Softmax, KL, JS, shift metric | Complete |
| `holistic.py` | FID, CLIP-I, DINO, AES | Complete |
| `benchmark.py` | Single instance, batch, serialisation, thresholds | Complete |

## Future Work

- Add support for real specialist models with proper weight loading.
- Implement segmentation and inpainting backends (SAM, SD Inpaint).
- Add structured captioning with VLMs (BLIP2, LLaVA).
- Tune thresholds per dimension using validation data.
- Add visualisation tools for similarity matrices and patterns.
