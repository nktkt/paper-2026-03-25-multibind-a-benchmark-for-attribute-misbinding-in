"""
Similarity matrix construction and delta computation.

Implements Eq 1 and Eq 2 from the MultiBind paper:

  S_gt[i,j]  = sim_d(f_i^gt, f_j^gt)    # GT-to-GT similarity
  S_gen[i,j] = sim_d(f_i^gen, f_j^gt)   # Gen-to-GT similarity
  Delta[i,j] = S_gen[i,j] - S_gt[i,j]   # Baseline-corrected delta

The delta matrix captures how much the generated image's subject i
resembles GT subject j, relative to how much GT subject i resembles
GT subject j.  Positive delta on the diagonal means the generated
subject preserved the attribute; positive off-diagonal means confusion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multibind.evaluation.specialists import DimensionSpecialist, cosine_similarity_matrix


@dataclass
class SimilarityMatrices:
    """
    Container for the similarity and delta matrices for one dimension.

    Attributes
    ----------
    S_gt : np.ndarray of shape (N, N)
        Ground-truth self-similarity matrix.
    S_gen : np.ndarray of shape (N, N)
        Generated-to-GT cross-similarity matrix.
    delta : np.ndarray of shape (N, N)
        Baseline-corrected delta = S_gen - S_gt.
    dimension : str
        Name of the attribute dimension.
    """

    S_gt: np.ndarray
    S_gen: np.ndarray
    delta: np.ndarray
    dimension: str = ""


def build_similarity_matrix(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray,
    specialist: DimensionSpecialist | None = None,
) -> np.ndarray:
    """
    Build a pairwise similarity matrix.

    S[i,j] = sim(embeddings_a[i], embeddings_b[j])

    Parameters
    ----------
    embeddings_a : (N, D) array
    embeddings_b : (M, D) array
    specialist : optional specialist that may override similarity computation
                 (e.g. PoseSpecialist uses keypoint distance instead of cosine)

    Returns
    -------
    S : (N, M) similarity matrix
    """
    if specialist is not None:
        return specialist.compute_similarity_from_embeddings(embeddings_a, embeddings_b)
    return cosine_similarity_matrix(embeddings_a, embeddings_b)


def compute_delta_matrix(
    S_gt: np.ndarray,
    S_gen: np.ndarray,
) -> np.ndarray:
    """
    Compute the baseline-corrected delta matrix (Eq 2).

    Delta[i,j] = S_gen[i,j] - S_gt[i,j]

    Parameters
    ----------
    S_gt  : (N, N) GT self-similarity matrix.
    S_gen : (N, N) Gen-to-GT cross-similarity matrix.

    Returns
    -------
    delta : (N, N) baseline-corrected delta matrix.
    """
    assert S_gt.shape == S_gen.shape, (
        f"Shape mismatch: S_gt {S_gt.shape} vs S_gen {S_gen.shape}"
    )
    return S_gen - S_gt


def compute_all_similarity_matrices(
    gt_embeddings: np.ndarray,
    gen_embeddings: np.ndarray,
    specialist: DimensionSpecialist | None = None,
    dimension_name: str = "",
) -> SimilarityMatrices:
    """
    Compute S_gt, S_gen, and delta for a single attribute dimension.

    Parameters
    ----------
    gt_embeddings  : (N, D) GT subject embeddings
    gen_embeddings : (N, D) Generated subject embeddings
                     (already matched to GT slots in the same order)
    specialist     : optional specialist for custom similarity
    dimension_name : name of the attribute dimension

    Returns
    -------
    SimilarityMatrices containing S_gt, S_gen, delta.
    """
    # Eq 1: S_gt[i,j] = sim(f_i^gt, f_j^gt)
    S_gt = build_similarity_matrix(gt_embeddings, gt_embeddings, specialist)

    # Eq 1: S_gen[i,j] = sim(f_i^gen, f_j^gt)
    S_gen = build_similarity_matrix(gen_embeddings, gt_embeddings, specialist)

    # Eq 2: Delta = S_gen - S_gt
    delta = compute_delta_matrix(S_gt, S_gen)

    return SimilarityMatrices(
        S_gt=S_gt,
        S_gen=S_gen,
        delta=delta,
        dimension=dimension_name,
    )
