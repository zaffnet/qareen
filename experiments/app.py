"""Gradio demo: search the experiment's products and tune alpha and lambda."""

import gradio as gr
from marqo_fashion import FASHION_MODEL, embed_products, load_products
from PIL import Image

from qareen import Embedder, select_examples

products = load_products()
corpus = embed_products(products, FASHION_MODEL)
embedder = Embedder(FASHION_MODEL)


def search(
    text: str, image: Image.Image | None, alpha: float, mmr_lambda: float, k: int
) -> list[tuple[Image.Image, str]]:
    """Return the selected products as captioned images."""
    if not text and image is None:
        return []
    query = embedder.embed([text], [image])
    picked = select_examples(query, corpus, k=k, alpha=alpha, mmr_lambda=mmr_lambda)
    return [(products[row]["image"], products[row]["title"]) for row in picked]


demo = gr.Interface(
    search,
    inputs=[
        gr.Textbox(label="Text"),
        gr.Image(type="pil", label="Image"),
        gr.Slider(0, 1, value=0.5, label="alpha: 0 is text only, 1 is image only"),
        gr.Slider(0, 1, value=0.8, label="lambda: 1 is relevance only, 0 is diversity only"),
        gr.Slider(1, 20, value=5, step=1, label="k"),
    ],
    outputs=gr.Gallery(label="Selected examples", columns=5),
    title="qareen",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
