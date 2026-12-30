"""Embed text and images with an OpenCLIP model from the Hugging Face Hub."""

from collections.abc import Sequence

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import trange

from qareen.selection import Embeddings


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Embedder:
    """A CLIP or SigLIP model that maps text and images into one space.

    Args:
        model_id: Hub repository with OpenCLIP weights, such as `Marqo/marqo-fashionSigLIP`.
        device: Torch device. Defaults to CUDA, then MPS, then CPU.
    """

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.device = device or _default_device()
        name = f"hf-hub:{model_id}"
        self._model, self._preprocess = open_clip.create_model_from_pretrained(
            name, device=self.device
        )
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(name)

    @torch.inference_mode()
    def embed(
        self,
        texts: Sequence[str | None],
        images: Sequence[Image.Image | None],
        batch_size: int = 64,
    ) -> Embeddings:
        """Embed paired texts and images, where `None` marks a missing modality.

        Raises:
            ValueError: If `texts` and `images` differ in length.
        """
        if len(texts) != len(images):
            raise ValueError(f"got {len(texts)} texts but {len(images)} images")
        dim = self._model.encode_text(self._tokenizer([""]).to(self.device)).shape[-1]
        text_rows = np.zeros((len(texts), dim), dtype=np.float32)
        image_rows = np.zeros_like(text_rows)

        for start in trange(0, len(texts), batch_size, desc="Embedding", disable=None):
            stop = start + batch_size
            batch_texts = {i: t for i, t in enumerate(texts[start:stop], start) if t}
            if batch_texts:
                tokens = self._tokenizer(list(batch_texts.values())).to(self.device)
                features = self._model.encode_text(tokens, normalize=True)
                text_rows[list(batch_texts)] = features.cpu().numpy()
            batch_images = {i: im for i, im in enumerate(images[start:stop], start) if im}
            if batch_images:
                pixels = torch.stack([self._preprocess(im) for im in batch_images.values()])
                features = self._model.encode_image(pixels.to(self.device), normalize=True)
                image_rows[list(batch_images)] = features.cpu().numpy()
        return Embeddings(text=text_rows, image=image_rows)
