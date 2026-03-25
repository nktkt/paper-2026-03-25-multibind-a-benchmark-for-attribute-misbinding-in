# Implementation Assumptions

This document lists assumptions made during implementation, since the full
paper text may contain details not captured in the equation summary.

## Data Schema

1. **Minimum 2 subjects**: MultiBind evaluates attribute binding between
   subjects, so each instance requires N >= 2 subjects.

2. **Subject indexing**: Subjects are 0-indexed, and subject_id values must
   form a contiguous range [0, N).

3. **Attribute dimensions**: The paper defines 4 attribute dimensions split
   into two categories:
   - Preserve attributes: face_identity, appearance (should not change)
   - Edit attributes: pose, expression (may change per prompt)

4. **Entity-indexed prompts**: Prompts use `{eN}` placeholders for entity N.
   This allows explicit control over which attributes are assigned to which
   subject.

## Similarity Matrices

5. **Cosine similarity**: Used for face identity, appearance, and expression.
   Range is [-1, 1] for normalised embeddings.

6. **Pose similarity**: Defined as 1 - normalised keypoint distance, giving
   a range of [0, 1].

7. **Self-similarity baseline**: S_gt[i,i] = 1.0 for cosine similarity with
   unit-normalised embeddings. This means Delta[i,i] can only be <= 0 for
   cosine-based specialists when gen != gt.

## Binary Indicators

8. **Threshold defaults**: Both thresh_cons and thresh_conf default to 0.0.
   The paper likely tunes these per dimension; we use 0 as a baseline.

9. **Cons is diagonal-only**: Cons[i,j] is always 0 for i != j. Only the
   diagonal entry Cons[i,i] can be 1.

10. **Conf excludes diagonal**: Conf[i,j] is always 0 for i == j.

## Image Patterns

11. **Pattern priority**: When multiple patterns could apply, we check in
    order: Perfect, Swap, Dominance, Blending, Other. This matches the
    paper's presentation order.

12. **Swap requires all off-diagonal**: For Swap, n_conf > 0, max(r_i) <= 1,
    and max(c_j) <= 1. This means each generated subject maps to at most
    one GT subject, and each GT is targeted at most once.

13. **Dominance uniqueness**: Dominance requires exactly one column j with
    c_j == |I|. If multiple columns achieve this, it is not classified as
    Dominance.

## JS Divergence

14. **Softmax temperature**: We use temperature = 1.0 for the row-wise
    softmax (Eq 15). The paper does not specify a temperature parameter.

15. **Natural logarithm**: JS divergence uses natural logarithm, giving
    a maximum of ln(2) for completely different distributions.

## Specialists

16. **Fallback mode**: When real models (ArcFace, DINO, etc.) are not
    available, fallback specialists generate deterministic pseudo-embeddings
    from image pixel statistics. These embeddings produce consistent
    similarities for identical images but do not carry real semantic meaning.

17. **Pose embedding format**: Keypoints are stored as (x, y) pairs
    normalised to [0, 1], flattened to a 1D vector.

## Matching

18. **Hungarian algorithm**: We use the scipy linear_sum_assignment for
    optimal 1-to-1 matching. Matches below the IoU threshold are discarded.

19. **Default IoU threshold**: 0.3, following common practice in detection
    benchmarks. The paper may use a different value.
