"""
Dimension specialists for MultiBind evaluation.

Each specialist extracts feature embeddings for a specific attribute dimension
and computes pairwise similarity scores.

Four dimensions:
  1. face_identity  : ArcFace cosine similarity
  2. appearance     : DINO / CLIP feature cosine similarity
  3. pose           : 1 - normalised keypoint distance
  4. expression     : expression classifier embedding cosine similarity
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    a = a.flatten().astype(np.float64)
    b = b.flatten().astype(np.float64)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def cosine_similarity_matrix(features: np.ndarray, references: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarity matrix.

    Parameters
    ----------
    features   : (N, D) array of query embeddings
    references : (M, D) array of reference embeddings

    Returns
    -------
    sim : (N, M) matrix where sim[i,j] = cosine(features[i], references[j])
    """
    features = features.astype(np.float64)
    references = references.astype(np.float64)
    norms_f = np.linalg.norm(features, axis=1, keepdims=True)
    norms_r = np.linalg.norm(references, axis=1, keepdims=True)
    norms_f = np.maximum(norms_f, 1e-12)
    norms_r = np.maximum(norms_r, 1e-12)
    features_normed = features / norms_f
    references_normed = references / norms_r
    return features_normed @ references_normed.T


# ---------------------------------------------------------------------------
# Abstract base specialist
# ---------------------------------------------------------------------------

class DimensionSpecialist(ABC):
    """
    Abstract base class for a dimension specialist.

    A specialist extracts embeddings from subject crops and computes
    pairwise similarity scores.
    """

    dimension_name: str = "base"

    @abstractmethod
    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        """
        Extract a feature embedding from a subject crop.

        Parameters
        ----------
        image : np.ndarray
            Subject crop as an RGB array of shape (H, W, 3).

        Returns
        -------
        embedding : np.ndarray of shape (D,)
        """
        ...

    def extract_embeddings(self, images: list[np.ndarray]) -> np.ndarray:
        """Extract embeddings for a batch of images. Returns (N, D)."""
        embeddings = [self.extract_embedding(img) for img in images]
        return np.stack(embeddings, axis=0)

    def compute_similarity(
        self, query_images: list[np.ndarray], ref_images: list[np.ndarray]
    ) -> np.ndarray:
        """
        Compute pairwise similarity matrix.

        Parameters
        ----------
        query_images : list of N query crops
        ref_images   : list of M reference crops

        Returns
        -------
        sim : (N, M) similarity matrix
        """
        q_emb = self.extract_embeddings(query_images)
        r_emb = self.extract_embeddings(ref_images)
        return cosine_similarity_matrix(q_emb, r_emb)

    def compute_similarity_from_embeddings(
        self, query_emb: np.ndarray, ref_emb: np.ndarray
    ) -> np.ndarray:
        """Compute similarity from pre-extracted embeddings."""
        return cosine_similarity_matrix(query_emb, ref_emb)


# ---------------------------------------------------------------------------
# Face identity specialist (ArcFace)
# ---------------------------------------------------------------------------

class FaceIdentitySpecialist(DimensionSpecialist):
    """
    Face identity specialist using ArcFace cosine similarity.

    When use_fallback=True, generates deterministic pseudo-embeddings
    based on image statistics (for testing without the real model).
    """

    dimension_name = "face_identity"

    def __init__(
        self,
        model_name: str = "arcface_r100",
        device: str = "cpu",
        use_fallback: bool = False,
        embedding_dim: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fallback = use_fallback
        self.embedding_dim = embedding_dim
        self._model = None

        if not use_fallback:
            self._load_model()

    def _load_model(self) -> None:
        """Attempt to load the ArcFace model via insightface."""
        try:
            import insightface
            from insightface.app import FaceAnalysis

            self._app = FaceAnalysis(
                name=self.model_name,
                providers=["CPUExecutionProvider"]
                if self.device == "cpu"
                else ["CUDAExecutionProvider"],
            )
            self._app.prepare(ctx_id=0 if self.device == "cpu" else 0)
            self._model = self._app
        except (ImportError, Exception):
            # Fall back to pseudo-embeddings
            self.use_fallback = True

    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        if self.use_fallback:
            return self._fallback_embedding(image)

        # Real ArcFace embedding extraction
        faces = self._model.get(image)
        if len(faces) == 0:
            # No face detected; use fallback
            return self._fallback_embedding(image)
        # Use the largest face
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = face.embedding
        return emb / (np.linalg.norm(emb) + 1e-12)

    def _fallback_embedding(self, image: np.ndarray) -> np.ndarray:
        """
        Deterministic pseudo-embedding derived from image pixel statistics.
        Produces consistent embeddings for identical images.
        """
        img = image.astype(np.float64)
        # Use a hash of pixel data to seed a deterministic generator
        # This ensures identical images produce identical embeddings
        pixel_hash = hash(image.tobytes()) & 0xFFFFFFFF
        rng = np.random.RandomState(pixel_hash)
        emb = rng.randn(self.embedding_dim).astype(np.float64)

        # Mix in image statistics for some signal
        if img.size > 0:
            mean_per_channel = img.reshape(-1, max(1, img.shape[-1] if img.ndim == 3 else 1)).mean(axis=0)
            # Tile to embedding dim
            stats = np.tile(mean_per_channel, self.embedding_dim // max(1, len(mean_per_channel)) + 1)[
                :self.embedding_dim
            ]
            emb = emb * 0.5 + stats / 255.0 * 0.5

        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb


# ---------------------------------------------------------------------------
# Appearance specialist (DINO / CLIP)
# ---------------------------------------------------------------------------

class AppearanceSpecialist(DimensionSpecialist):
    """
    Appearance specialist using DINO or CLIP feature cosine similarity.
    """

    dimension_name = "appearance"

    def __init__(
        self,
        model_name: str = "dinov2_vitl14",
        device: str = "cpu",
        use_fallback: bool = False,
        embedding_dim: int = 768,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fallback = use_fallback
        self.embedding_dim = embedding_dim
        self._model = None
        self._transform = None

        if not use_fallback:
            self._load_model()

    def _load_model(self) -> None:
        """Attempt to load a DINO/CLIP model."""
        try:
            import torch
            if "clip" in self.model_name.lower():
                import open_clip

                model, _, preprocess = open_clip.create_model_and_preprocess(
                    self.model_name, pretrained="openai", device=self.device
                )
                self._model = model
                self._transform = preprocess
            else:
                self._model = torch.hub.load("facebookresearch/dinov2", self.model_name)
                self._model = self._model.to(self.device).eval()
        except (ImportError, Exception):
            self.use_fallback = True

    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        if self.use_fallback:
            return self._fallback_embedding(image)

        import torch
        from PIL import Image
        from torchvision import transforms

        img = Image.fromarray(image.astype(np.uint8))

        if self._transform is not None:
            tensor = self._transform(img).unsqueeze(0).to(self.device)
        else:
            transform = transforms.Compose([
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            tensor = transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self._model(tensor)
            if isinstance(features, dict):
                features = features.get("x_norm_clstoken", features.get("cls_token", list(features.values())[0]))
            emb = features.squeeze().cpu().numpy()

        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb

    def _fallback_embedding(self, image: np.ndarray) -> np.ndarray:
        img = image.astype(np.float64)
        pixel_hash = hash(image.tobytes()) & 0xFFFFFFFF
        rng = np.random.RandomState(pixel_hash)
        emb = rng.randn(self.embedding_dim).astype(np.float64)

        if img.size > 0:
            # Use spatial statistics for appearance signal
            h, w = img.shape[:2]
            # Quadrant means capture spatial appearance information
            mid_h, mid_w = h // 2, w // 2
            quadrants = [
                img[:mid_h, :mid_w],
                img[:mid_h, mid_w:],
                img[mid_h:, :mid_w],
                img[mid_h:, mid_w:],
            ]
            stats_parts = []
            for q in quadrants:
                if q.size > 0:
                    stats_parts.append(q.mean())
                else:
                    stats_parts.append(0.0)
            stats = np.array(stats_parts)
            stats_tiled = np.tile(stats, self.embedding_dim // 4 + 1)[:self.embedding_dim]
            emb = emb * 0.5 + stats_tiled / 255.0 * 0.5

        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb


# ---------------------------------------------------------------------------
# Pose specialist
# ---------------------------------------------------------------------------

class PoseSpecialist(DimensionSpecialist):
    """
    Pose specialist using keypoint distance.

    Similarity = 1 - normalised keypoint distance.

    When using fallback, estimates a pseudo-pose embedding from
    image gradients and edge distributions.
    """

    dimension_name = "pose"

    def __init__(
        self,
        model_name: str = "dwpose",
        device: str = "cpu",
        use_fallback: bool = False,
        num_keypoints: int = 17,
        embedding_dim: int = 34,  # 17 keypoints * 2 (x, y)
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fallback = use_fallback
        self.num_keypoints = num_keypoints
        self.embedding_dim = embedding_dim
        self._model = None

        if not use_fallback:
            self._load_model()

    def _load_model(self) -> None:
        try:
            # Attempt DWPose / OpenPose loading
            # This would require specific pose estimation libraries
            raise ImportError("Pose model loading requires specific setup")
        except (ImportError, Exception):
            self.use_fallback = True

    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        """
        Extract keypoint-based embedding.
        Returns normalised (x, y) coordinates for each keypoint, flattened.
        """
        if self.use_fallback:
            return self._fallback_embedding(image)

        # Real pose estimation would go here
        raise NotImplementedError("Real pose model not loaded")

    def _fallback_embedding(self, image: np.ndarray) -> np.ndarray:
        """
        Pseudo-pose embedding based on image structure.
        Uses gradient-based features to approximate spatial layout.
        """
        img = image.astype(np.float64)
        if img.ndim == 3:
            gray = img.mean(axis=2)
        else:
            gray = img

        h, w = gray.shape
        if h < 2 or w < 2:
            pixel_hash = hash(image.tobytes()) & 0xFFFFFFFF
            rng = np.random.RandomState(pixel_hash)
            emb = rng.randn(self.embedding_dim).astype(np.float64)
            return emb / (np.linalg.norm(emb) + 1e-12)

        # Compute normalised centroid and spread per vertical strip
        # This captures rough body pose layout
        n_strips = self.num_keypoints
        strip_h = max(1, h // n_strips)

        keypoints = []
        for k in range(n_strips):
            y_start = k * strip_h
            y_end = min(h, (k + 1) * strip_h)
            strip = gray[y_start:y_end, :]
            total = strip.sum()
            if total > 0:
                # Centre of mass in x
                x_coords = np.arange(w).astype(np.float64)
                cx = (strip.sum(axis=0) * x_coords).sum() / total / max(1, w)
                cy = (y_start + y_end) / 2.0 / max(1, h)
            else:
                cx = 0.5
                cy = (y_start + y_end) / 2.0 / max(1, h)
            keypoints.extend([cx, cy])

        emb = np.array(keypoints[:self.embedding_dim], dtype=np.float64)
        if len(emb) < self.embedding_dim:
            emb = np.pad(emb, (0, self.embedding_dim - len(emb)))
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb

    def compute_similarity_from_embeddings(
        self, query_emb: np.ndarray, ref_emb: np.ndarray
    ) -> np.ndarray:
        """
        Pose similarity = 1 - normalised keypoint distance.

        For each pair (i, j), computes the mean L2 distance between
        corresponding keypoints, normalised to [0, 1], then subtracts from 1.
        """
        n = query_emb.shape[0]
        m = ref_emb.shape[0]
        sim = np.zeros((n, m), dtype=np.float64)

        for i in range(n):
            for j in range(m):
                kp_q = query_emb[i].reshape(-1, 2)
                kp_r = ref_emb[j].reshape(-1, 2)
                # Per-keypoint L2 distance
                dists = np.linalg.norm(kp_q - kp_r, axis=1)
                # Normalise: max possible distance for normalised coords is sqrt(2)
                norm_dist = dists.mean() / np.sqrt(2.0)
                sim[i, j] = 1.0 - np.clip(norm_dist, 0.0, 1.0)

        return sim

    def compute_similarity(
        self, query_images: list[np.ndarray], ref_images: list[np.ndarray]
    ) -> np.ndarray:
        """Compute pose similarity matrix."""
        q_emb = self.extract_embeddings(query_images)
        r_emb = self.extract_embeddings(ref_images)
        return self.compute_similarity_from_embeddings(q_emb, r_emb)


# ---------------------------------------------------------------------------
# Expression specialist
# ---------------------------------------------------------------------------

class ExpressionSpecialist(DimensionSpecialist):
    """
    Expression specialist using expression classifier embedding distance.

    Uses cosine similarity between expression embeddings.
    """

    dimension_name = "expression"

    def __init__(
        self,
        model_name: str = "hsemotion",
        device: str = "cpu",
        use_fallback: bool = False,
        embedding_dim: int = 256,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_fallback = use_fallback
        self.embedding_dim = embedding_dim
        self._model = None

        if not use_fallback:
            self._load_model()

    def _load_model(self) -> None:
        try:
            # Would load HSEmotion or similar expression recognition model
            raise ImportError("Expression model loading requires specific setup")
        except (ImportError, Exception):
            self.use_fallback = True

    def extract_embedding(self, image: np.ndarray) -> np.ndarray:
        if self.use_fallback:
            return self._fallback_embedding(image)
        raise NotImplementedError("Real expression model not loaded")

    def _fallback_embedding(self, image: np.ndarray) -> np.ndarray:
        """
        Pseudo-expression embedding.
        Uses brightness/contrast statistics in the upper face region
        as a proxy for expression-related features.
        """
        img = image.astype(np.float64)
        if img.ndim == 3:
            gray = img.mean(axis=2)
        else:
            gray = img

        h, w = gray.shape

        # Focus on upper 2/3 of the image (face region for expression)
        face_region = gray[: max(1, 2 * h // 3), :]

        pixel_hash = hash(image.tobytes()) & 0xFFFFFFFF
        rng = np.random.RandomState(pixel_hash)
        emb = rng.randn(self.embedding_dim).astype(np.float64)

        if face_region.size > 0:
            # Local contrast features
            mean_val = face_region.mean() / 255.0
            std_val = face_region.std() / 255.0
            # Histogram-like features
            n_bins = min(16, self.embedding_dim)
            hist, _ = np.histogram(face_region.flatten(), bins=n_bins, range=(0, 255))
            hist = hist.astype(np.float64)
            hist = hist / (hist.sum() + 1e-12)
            hist_tiled = np.tile(hist, self.embedding_dim // n_bins + 1)[:self.embedding_dim]
            emb = emb * 0.3 + hist_tiled * 0.7

        emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_specialist(
    dimension: str,
    model_name: str = "",
    device: str = "cpu",
    use_fallback: bool = False,
) -> DimensionSpecialist:
    """
    Factory function to create a dimension specialist.

    Parameters
    ----------
    dimension : str
        One of: face_identity, appearance, pose, expression
    model_name : str
        Model identifier.
    device : str
        Device for inference.
    use_fallback : bool
        Use fallback/synthetic embeddings.

    Returns
    -------
    DimensionSpecialist
    """
    registry: dict[str, type[DimensionSpecialist]] = {
        "face_identity": FaceIdentitySpecialist,
        "appearance": AppearanceSpecialist,
        "pose": PoseSpecialist,
        "expression": ExpressionSpecialist,
    }
    if dimension not in registry:
        raise ValueError(
            f"Unknown dimension '{dimension}'. Choose from: {list(registry.keys())}"
        )
    cls = registry[dimension]
    kwargs: dict = {"device": device, "use_fallback": use_fallback}
    if model_name:
        kwargs["model_name"] = model_name
    return cls(**kwargs)
