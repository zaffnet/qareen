"""Fuse text and image embeddings, then select examples with MMR."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class Embeddings:
    """Unit-length text and image embeddings, one row per item.

    A row of zeros marks a missing modality.
    """

    text: FloatArray
    image: FloatArray

    def save(self, path: Path) -> None:
        """Write both arrays to an `.npz` file."""
        np.savez(path, text=self.text, image=self.image)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read arrays written by `save`."""
        with np.load(path) as arrays:
            return cls(text=arrays["text"], image=arrays["image"])


def fuse(embeddings: Embeddings, alpha: float) -> FloatArray:
    """Blend each item's modalities into one unit vector.

    Args:
        embeddings: Items to blend.
        alpha: Image weight, from 0 (text only) to 1 (image only). Items with a single
            modality ignore it.

    Raises:
        ValueError: If `alpha` is outside [0, 1] or an item has neither modality.
    """
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    has_text = embeddings.text.any(axis=1, keepdims=True)
    has_image = embeddings.image.any(axis=1, keepdims=True)
    if not (has_text | has_image).all():
        raise ValueError("every item needs text or an image")
    image_weight = np.where(has_text & has_image, alpha, has_image).astype(np.float32)
    blended = image_weight * embeddings.image + (1 - image_weight) * embeddings.text
    return blended / np.linalg.norm(blended, axis=1, keepdims=True)


def mmr(
    query: FloatArray, candidates: FloatArray, *, k: int, mmr_lambda: float, pool_size: int
) -> list[int]:
    """Select candidates by maximal marginal relevance (Carbonell & Goldstein, 1998).

    Args:
        query: Unit vector of shape `(d,)`.
        candidates: Unit vectors of shape `(n, d)`.
        k: Number of candidates to select.
        mmr_lambda: 1 ranks by relevance alone; lower values penalise similarity to
            candidates already selected.
        pool_size: Only this many of the most relevant candidates are considered.

    Returns:
        Row indices into `candidates`, in selection order.

    Raises:
        ValueError: If `mmr_lambda` is outside [0, 1].
    """
    if not 0 <= mmr_lambda <= 1:
        raise ValueError(f"mmr_lambda must be in [0, 1], got {mmr_lambda}")
    relevance = candidates @ query
    pool = np.argsort(-relevance, kind="stable")[: max(k, pool_size)]
    relevance, candidates = relevance[pool], candidates[pool]

    selected = [0]
    redundancy = candidates @ candidates[0]
    while len(selected) < min(k, len(pool)):
        score = mmr_lambda * relevance - (1 - mmr_lambda) * redundancy
        score[selected] = -np.inf
        best = int(score.argmax())
        selected.append(best)
        redundancy = np.maximum(redundancy, candidates @ candidates[best])
    return pool[selected].tolist()


def select_examples(
    query: Embeddings,
    corpus: Embeddings,
    *,
    k: int = 5,
    alpha: float = 0.5,
    mmr_lambda: float = 0.8,
    pool_size: int = 100,
) -> list[int]:
    """Select `k` corpus rows that are relevant to a one-row query and differ from each other.

    See `fuse` for `alpha` and `mmr` for the other arguments.
    """
    return mmr(
        fuse(query, alpha)[0],
        fuse(corpus, alpha),
        k=k,
        mmr_lambda=mmr_lambda,
        pool_size=pool_size,
    )
