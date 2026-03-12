"""
Text -> Vector lesson script
Task A: manual One-hot encoding
Task B: pretrained GloVe similarity + 2D visualization
"""

from __future__ import annotations

import argparse
import re
import urllib.request
import zipfile
from pathlib import Path

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
from gensim.models import KeyedVectors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def tokenize_en(sentence: str) -> list[str]:
    """Simple tokenizer for this demo (letters only, lowercased)."""
    return re.findall(r"[a-zA-Z]+", sentence.lower())


def build_vocab(sentences: list[str]) -> tuple[list[str], dict[str, int]]:
    words: set[str] = set()
    for sentence in sentences:
        words.update(tokenize_en(sentence))
    vocab = sorted(words)
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    return vocab, word_to_idx


def one_hot_vector(word: str, vocab_size: int, word_to_idx: dict[str, int]) -> np.ndarray:
    vec = np.zeros(vocab_size, dtype=int)
    vec[word_to_idx[word]] = 1
    return vec


def run_task_a() -> None:
    print("\n===== Task A: Manual One-hot =====")
    sentences = [
        "I love NLP",
        "I love deep learning",
        "NLP is fun",
    ]
    print("Sentences:")
    for s in sentences:
        print("-", s)

    vocab, word_to_idx = build_vocab(sentences)
    print("\nVocabulary (word -> index):")
    for w in vocab:
        print(f"{w:>10} -> {word_to_idx[w]}")

    print("\nOne-hot vectors (word -> vector):")
    for w in vocab:
        vec = one_hot_vector(w, len(vocab), word_to_idx)
        print(f"{w:>10} -> {vec.tolist()}")

    print("\nSentence to one-hot matrices:")
    for s in sentences:
        tokens = tokenize_en(s)
        matrix = np.array([one_hot_vector(t, len(vocab), word_to_idx) for t in tokens])
        print(f"- {s}")
        print(f"  tokens: {tokens}")
        print(f"  shape: {matrix.shape}")


def download_with_progress(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {url}")
    print(f"Target: {out_path.resolve()}")
    progress_state = {"last_pct": -1}

    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100 / total_size
        pct_int = int(pct)
        if pct_int > progress_state["last_pct"]:
            progress_state["last_pct"] = pct_int
            print(f"  {pct_int:3d}% ({downloaded / 1e6:.1f}/{total_size / 1e6:.1f} MB)")

    urllib.request.urlretrieve(url, out_path, reporthook=_hook)
    print("\nDownload done.")


def ensure_stanford_glove_txt(data_dir: Path, dim: int = 100) -> Path:
    """
    Fallback path when gensim downloader is blocked:
    1) Download glove.6B.zip from Stanford
    2) Extract glove.6B.{dim}d.txt
    3) Return the txt file for direct gensim loading (no_header=True)
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "glove.6B.zip"
    glove_txt = data_dir / f"glove.6B.{dim}d.txt"

    if not glove_txt.exists():
        if not zip_path.exists():
            download_with_progress("https://nlp.stanford.edu/data/glove.6B.zip", zip_path)

        print(f"Extracting {glove_txt.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract(glove_txt.name, path=data_dir)
        print("Extraction done.")

    return glove_txt


def load_pretrained_glove(data_dir: Path, dim: int = 100, source: str = "local") -> KeyedVectors:
    """
    source="local": use Stanford local fallback directly (recommended in restricted networks)
    source="gensim": force gensim downloader only
    source="auto": try gensim downloader first, then fallback local
    """
    if source in {"gensim", "auto"}:
        try:
            print("Trying gensim.downloader.load('glove-wiki-gigaword-100') ...")
            return api.load("glove-wiki-gigaword-100")
        except Exception as err:
            if source == "gensim":
                raise RuntimeError(f"gensim downloader failed: {err}") from err
            print(f"gensim downloader failed: {err}")
            print("Switching to Stanford GloVe local fallback.")

    glove_txt = ensure_stanford_glove_txt(data_dir, dim=dim)
    print(f"Loading local vectors via gensim: {glove_txt.resolve()}")
    model = KeyedVectors.load_word2vec_format(str(glove_txt), binary=False, no_header=True)
    return model


def reduce_to_2d(vectors: np.ndarray, method: str = "pca") -> np.ndarray:
    if method == "pca":
        reducer = PCA(n_components=2, random_state=42)
        return reducer.fit_transform(vectors)
    if method == "tsne":
        # t-SNE requires perplexity < n_samples; keep it safe for small word sets.
        perplexity = min(5, max(2, len(vectors) - 1))
        reducer = TSNE(
            n_components=2,
            random_state=42,
            perplexity=perplexity,
            max_iter=1000,
            init="pca",
        )
        return reducer.fit_transform(vectors)
    raise ValueError("method must be 'pca' or 'tsne'")


def plot_words_2d(words: list[str], points_2d: np.ndarray, method: str, output: Path) -> None:
    plt.figure(figsize=(9, 6))
    plt.scatter(points_2d[:, 0], points_2d[:, 1], s=70, c="#1f77b4")

    for i, w in enumerate(words):
        plt.text(points_2d[i, 0] + 0.02, points_2d[i, 1] + 0.02, w, fontsize=10)

    plt.title(f"GloVe word vectors in 2D ({method.upper()})")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output, dpi=180)
    plt.close()


def run_task_b(method: str = "pca", data_dir: Path = Path("data"), source: str = "local") -> None:
    print("\n===== Task B: GloVe + Similarity =====")
    print("Loading pretrained embeddings (GloVe)...")
    print("First run may download model files. Please wait...")

    model = load_pretrained_glove(data_dir=data_dir, dim=100, source=source)

    target = "king"
    topn = 5
    neighbors = model.most_similar(target, topn=topn)
    print(f"\nTop {topn} nearest words to '{target}':")
    for word, score in neighbors:
        print(f"{word:>12}  cosine={score:.4f}")

    # Words to visualize around 'king'
    seed_words = ["king", "queen", "prince", "princess", "man", "woman"]
    nearest_words = [w for w, _ in neighbors]
    words = []
    for w in seed_words + nearest_words:
        if w in model and w not in words:
            words.append(w)

    vectors = np.array([model[w] for w in words])
    points_2d = reduce_to_2d(vectors, method=method)

    output = Path(f"king_neighbors_{method}.png")
    plot_words_2d(words, points_2d, method, output)
    print(f"\nSaved 2D plot: {output.resolve()}")
    print("Tip: switch method='tsne' to compare with PCA.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text -> Vector lesson script")
    parser.add_argument(
        "--task",
        choices=["a", "b", "all"],
        default="all",
        help="Run task A, task B, or both",
    )
    parser.add_argument(
        "--method",
        choices=["pca", "tsne"],
        default="pca",
        help="2D reduction method for task B",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory to store downloaded/converted embeddings",
    )
    parser.add_argument(
        "--source",
        choices=["local", "gensim", "auto"],
        default="local",
        help="Embedding load source for task B",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    if args.task in {"a", "all"}:
        run_task_a()
    if args.task in {"b", "all"}:
        run_task_b(method=args.method, data_dir=data_dir, source=args.source)


if __name__ == "__main__":
    main()
