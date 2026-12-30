# qareen

[![CI](https://github.com/zaffnet/qareen/actions/workflows/ci.yml/badge.svg)](https://github.com/zaffnet/qareen/actions/workflows/ci.yml)

qareen (قرين, "constant companion") selects few-shot examples for multimodal prompts, such as those
given to an LLM judge. It picks examples that are relevant to the input and different from each
other, using text and images together.

## Method

Each item has a text embedding $t$ and an image embedding $v$ from a CLIP or SigLIP model, both unit
length. A weight $\alpha$ blends them:

$$x_\alpha = \frac{\alpha v + (1 - \alpha) t}{\lVert \alpha v + (1 - \alpha) t \rVert}$$

Maximal marginal relevance (MMR) [1] then builds the selection $S$ one item at a time, choosing the
candidate $x$ that maximises

$$\lambda \cos(q, x) - (1 - \lambda) \max_{s \in S} \cos(x, s)$$

The text and image embeddings are stored separately, so $\alpha$ and $\lambda$ can change per query
without re-embedding anything. Search is exact.

## Results

The experiment selects 5 examples for each of 1,000 held-out products, from a pool of 20,951 products
in Marqo-GS women's fashion [2]. An example is relevant if it came from the same shopping search as
the query product. A query has 7.6 relevant products on average, so random selection would score
about 0.0004.

![Precision against diversity for each alpha, one panel per model](https://raw.githubusercontent.com/zaffnet/qareen/main/experiments/marqo_fashion.png)

Each curve runs from $\lambda = 1$ (left) to $\lambda = 0$ (right) in steps of 0.1. The table shows
precision@5 at $\lambda = 1$ with 95% confidence intervals.

| Model | Text only | Image only | Blend, α = 0.5 |
| --- | --- | --- | --- |
| [ViT-B-16-SigLIP](https://huggingface.co/timm/ViT-B-16-SigLIP) [3] | 0.201 ± 0.015 | 0.143 ± 0.013 | **0.232 ± 0.016** |
| [marqo-fashionSigLIP](https://huggingface.co/Marqo/marqo-fashionSigLIP) | 0.208 ± 0.016 | 0.149 ± 0.013 | **0.241 ± 0.016** |

- Blending beats either modality alone. The gain over text only is 15% for SigLIP and 16% for
  fashionSigLIP.
- A light diversity penalty is cheap. At α = 0.5, moving λ from 1 to 0.8 raises diversity by 14% in
  both models and lowers precision by 3% for SigLIP and 6% for fashionSigLIP.
- A heavy penalty is not. At α = 0.5, moving λ from 1 to 0.5 cuts precision by about half.

All 110 settings are in [marqo_fashion.csv](experiments/marqo_fashion.csv).

### Limitations

- The experiment measures selection, not the accuracy of an LLM that uses the selected examples.
- Relevance labels are incomplete: a suitable product from a different search counts as a miss.
- Diversity is measured with the same model that makes the selection, so its values are not
  comparable between models.
- The results cover one domain and one sixth of the dataset.

## Usage

```bash
pip install git+https://github.com/zaffnet/qareen
```

```python
from PIL import Image
from qareen import Embedder, select_examples

embedder = Embedder("Marqo/marqo-fashionSigLIP")
corpus = embedder.embed(
    texts=["red leather handbag", "blue cotton dress", "black running shoes"],
    images=[Image.open("bag.jpg"), Image.open("dress.jpg"), None],
)
query = embedder.embed(["designer handbag"], [Image.open("query.jpg")])

rows = select_examples(query, corpus, k=2, alpha=0.5, mmr_lambda=0.8)
```

`rows` holds indices into the corpus, in selection order. `None` marks a missing text or image. Any
Hugging Face model with OpenCLIP weights works.

## Reproduce

These commands need [uv](https://docs.astral.sh/uv/). The first run downloads about 2 GB of data and
weights.

```bash
git clone https://github.com/zaffnet/qareen && cd qareen
uv run experiments/marqo_fashion.py   # writes the table and the plot
uv run experiments/app.py             # interactive demo with alpha and lambda sliders
uv run pytest                         # add -m live to test with real model weights
```

## References

1. Carbonell and Goldstein (1998). [The use of MMR, diversity-based reranking for reordering
   documents and producing summaries](https://doi.org/10.1145/290941.291025). SIGIR.
2. Zhu, Jung and Clark (2024). [Generalized contrastive learning for multi-modal retrieval and
   ranking](https://arxiv.org/abs/2404.08535).
3. Zhai, Mustafa, Kolesnikov and Beyer (2023). [Sigmoid loss for language image
   pre-training](https://arxiv.org/abs/2303.15343).
