import numpy as np
import pytest
from PIL import Image

from qareen import Embedder


@pytest.mark.live
def test_text_matches_its_image_and_missing_modalities_are_zero() -> None:
    red, blue = Image.new("RGB", (64, 64), "red"), Image.new("RGB", (64, 64), "blue")
    embeddings = Embedder("timm/ViT-B-16-SigLIP").embed(
        ["a solid red square", "a solid blue square", None], [red, None, blue]
    )
    red_text, blue_text, no_text = embeddings.text
    red_image, no_image, blue_image = embeddings.image
    assert red_text @ red_image > red_text @ blue_image
    assert blue_text @ blue_image > blue_text @ red_image
    assert np.linalg.norm(red_image) == pytest.approx(1, abs=1e-4)
    assert not no_text.any()
    assert not no_image.any()
