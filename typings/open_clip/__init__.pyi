from collections.abc import Callable

from PIL import Image
from torch import Tensor
from torch.nn import Module

class CLIP(Module):
    def encode_text(self, text: Tensor, normalize: bool = False) -> Tensor: ...
    def encode_image(self, image: Tensor, normalize: bool = False) -> Tensor: ...

def create_model_from_pretrained(
    model_name: str, *, device: str
) -> tuple[CLIP, Callable[[Image.Image], Tensor]]: ...
def get_tokenizer(model_name: str) -> Callable[[list[str]], Tensor]: ...
