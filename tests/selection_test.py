from pathlib import Path

import numpy as np
import pytest

from qareen import Embeddings, fuse, mmr, select_examples


def rows(*vectors: tuple[float, float]) -> np.ndarray:
    return np.array(vectors, dtype=np.float32)


def test_alpha_moves_the_blend_from_text_to_image() -> None:
    item = Embeddings(text=rows((1, 0)), image=rows((0, 1)))
    assert fuse(item, 0.0) == pytest.approx(rows((1, 0)))
    assert fuse(item, 0.5) == pytest.approx(rows((0.5**0.5, 0.5**0.5)))
    assert fuse(item, 1.0) == pytest.approx(rows((0, 1)))


def test_single_modality_items_ignore_alpha() -> None:
    items = Embeddings(text=rows((1, 0), (0, 0)), image=rows((0, 0), (0, 1)))
    assert fuse(items, 0.0) == pytest.approx(rows((1, 0), (0, 1)))
    assert fuse(items, 1.0) == pytest.approx(rows((1, 0), (0, 1)))


def test_item_without_either_modality_is_rejected() -> None:
    with pytest.raises(ValueError, match="text or an image"):
        fuse(Embeddings(text=rows((0, 0)), image=rows((0, 0))), 0.5)


def test_lower_lambda_skips_a_duplicate() -> None:
    query = np.array([1, 0], dtype=np.float32)
    candidates = rows((0.6, -0.8), (0.8, 0.6), (0.8, 0.6))
    assert mmr(query, candidates, k=2, mmr_lambda=1.0, pool_size=3) == [1, 2]
    assert mmr(query, candidates, k=2, mmr_lambda=0.5, pool_size=3) == [1, 0]
    assert mmr(query, candidates, k=2, mmr_lambda=0.5, pool_size=2) == [1, 2]


def test_mmr_compares_against_every_selected_item() -> None:
    query = np.array([1, 0], dtype=np.float32)
    # Row 2 is far from row 1, the last pick, but almost identical to row 0, the first.
    candidates = rows((1, 0), (0.5, -0.866), (0.98, 0.199), (0.9, -0.436))
    assert mmr(query, candidates, k=3, mmr_lambda=0.4, pool_size=4) == [0, 1, 3]


def test_alpha_changes_which_example_is_selected() -> None:
    query = Embeddings(text=rows((1, 0)), image=rows((0, 1)))
    corpus = Embeddings(text=rows((1, 0), (0, 1)), image=rows((1, 0), (0, 1)))
    assert select_examples(query, corpus, k=1, alpha=0.0) == [0]
    assert select_examples(query, corpus, k=1, alpha=1.0) == [1]


def test_embeddings_survive_a_round_trip(tmp_path: Path) -> None:
    saved = Embeddings(text=rows((1, 0)), image=rows((0, 1)))
    saved.save(tmp_path / "items.npz")
    loaded = Embeddings.load(tmp_path / "items.npz")
    assert np.array_equal(loaded.text, saved.text)
    assert np.array_equal(loaded.image, saved.image)
