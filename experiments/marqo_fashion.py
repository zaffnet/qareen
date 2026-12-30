"""Measure how alpha and lambda trade relevance for diversity on Marqo-GS fashion products.

Each query is a held-out product. A selected example counts as relevant when it was returned
for the same shopping search as the query product.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from datasets import Dataset, load_dataset

from qareen import Embedder, Embeddings, fuse, mmr
from qareen.selection import FloatArray

BASE_MODEL = "timm/ViT-B-16-SigLIP"
FASHION_MODEL = "Marqo/marqo-fashionSigLIP"
ALPHAS = {0.0: "#84b9f3", 0.25: "#519ced", 0.5: "#257de0", 0.75: "#1757ac", 1.0: "#0e3d7e"}
LAMBDAS = [round(1 - step / 10, 1) for step in range(11)]
K = 5
POOL_SIZE = 100
N_QUERIES = 1000
SEED = 42

ROOT = Path(__file__).parent
CACHE_DIR = ROOT / ".cache"
RESULTS_CSV = ROOT / "marqo_fashion.csv"
RESULTS_PLOT = ROOT / "marqo_fashion.png"


def load_products() -> Dataset:
    """Load the first of the dataset's six shards."""
    return load_dataset(
        "Marqo/marqo-gs-woman-fashion",
        data_files="data/zero_shot-00000-of-00006.parquet",
        revision="5715098b13bc117a92358844229984f5d9348eef",
        split="train",
    )


def embed_products(products: Dataset, model_id: str) -> Embeddings:
    """Embed product titles and photos, reusing the cached result when there is one."""
    path = CACHE_DIR / f"{model_id.replace('/', '_')}.npz"
    if not path.exists():
        CACHE_DIR.mkdir(exist_ok=True)
        Embedder(model_id).embed(products["title"], products["image"]).save(path)
    return Embeddings.load(path)


def sample_queries(searches: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pick one product from each of `N_QUERIES` searches that leave at least `K` others."""
    names, counts = np.unique(searches, return_counts=True)
    chosen = rng.choice(names[counts > K], N_QUERIES, replace=False)
    return np.array([rng.choice(np.flatnonzero(searches == name)) for name in chosen])


def mean_pairwise_distance(vectors: FloatArray) -> float:
    """Average cosine distance over all pairs of unit vectors."""
    similarity = vectors @ vectors.T
    return float(1 - similarity[np.triu_indices(len(vectors), k=1)].mean())


def evaluate(embeddings: Embeddings, searches: np.ndarray, queries: np.ndarray) -> list[dict]:
    """Score every alpha and lambda pair, with 95% confidence half-widths over queries."""
    corpus = np.setdiff1d(np.arange(len(searches)), queries)
    # Diversity is measured at one fixed alpha so that settings are comparable.
    diversity_space = fuse(embeddings, 0.5)[corpus]
    rows = []
    for alpha in ALPHAS:
        fused = fuse(embeddings, alpha)
        candidates = fused[corpus]
        for mmr_lambda in LAMBDAS:
            scores = []
            for query in queries:
                picked = mmr(
                    fused[query], candidates, k=K, mmr_lambda=mmr_lambda, pool_size=POOL_SIZE
                )
                precision = (searches[corpus[picked]] == searches[query]).mean()
                scores.append((precision, mean_pairwise_distance(diversity_space[picked])))
            samples = np.array(scores)
            means = samples.mean(axis=0)
            half_widths = 1.96 * samples.std(axis=0, ddof=1) / len(samples) ** 0.5
            rows.append(
                {
                    "alpha": alpha,
                    "lambda": mmr_lambda,
                    "precision": round(means[0], 4),
                    "precision_ci95": round(half_widths[0], 4),
                    "diversity": round(means[1], 4),
                    "diversity_ci95": round(half_widths[1], 4),
                }
            )
    return rows


def plot(rows: list[dict]) -> None:
    """Draw one panel per model and one precision-diversity curve per alpha."""
    models = [BASE_MODEL, FASHION_MODEL]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    for axis, model in zip(axes, models, strict=True):
        for alpha, color in ALPHAS.items():
            curve = [row for row in rows if row["model"] == model and row["alpha"] == alpha]
            axis.plot(
                [row["diversity"] for row in curve],
                [row["precision"] for row in curve],
                color=color,
                linewidth=2,
                marker="o",
                markersize=5,
                label=f"{alpha:g}",
            )
        axis.set_title(model, loc="left", fontsize=11)
        axis.set_xlabel("Diversity (mean pairwise cosine distance)")
        axis.grid(color="#efefef")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"Precision@{K} (same search)")
    axes[1].legend(title="alpha (image weight)", frameon=False)
    figure.savefig(RESULTS_PLOT, dpi=160)


def main() -> None:
    """Run the experiment and write its table and plot next to this file."""
    products = load_products()
    searches = np.array(products["query"][:])
    queries = sample_queries(searches, np.random.default_rng(SEED))
    print(f"{len(products)} products, {len(np.unique(searches))} searches, {len(queries)} queries")
    rows = [
        {"model": model_id, **row}
        for model_id in (BASE_MODEL, FASHION_MODEL)
        for row in evaluate(embed_products(products, model_id), searches, queries)
    ]
    with RESULTS_CSV.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)


if __name__ == "__main__":
    main()
