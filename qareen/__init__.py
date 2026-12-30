"""Few-shot example selection over text and images with maximal marginal relevance."""

from qareen.embedder import Embedder
from qareen.selection import Embeddings, fuse, mmr, select_examples

__all__ = ["Embedder", "Embeddings", "fuse", "mmr", "select_examples"]
