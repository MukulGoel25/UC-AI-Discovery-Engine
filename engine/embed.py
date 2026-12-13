from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from engine import settings


def _st_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    name = settings.engine_cfg()["embed_model"]
    print(f"  loading {name} (first time downloads ~470 MB)")
    return SentenceTransformer(name, device="cpu")


def _tfidf_svd(texts: list[str], dims: int = 256) -> np.ndarray:
    from scipy.sparse import hstack
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    w = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=60000, min_df=3, sublinear_tf=True)
    X = hstack([w.fit_transform(texts), c.fit_transform(texts)]).tocsr()
    k = min(dims, X.shape[1] - 1, X.shape[0] - 1)
    Z = TruncatedSVD(n_components=k, random_state=7).fit_transform(X)
    return Z


def _norm(Z: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    n[n == 0] = 1
    return (Z / n).astype(np.float32)


def load() -> tuple[np.ndarray, list[str]]:
    if not settings.EMB_FILE.exists():
        raise SystemExit("No embeddings. Run: python pipeline.py embed")
    return np.load(settings.EMB_FILE).astype(np.float32), json.loads(settings.EMB_IDS.read_text())


def run(force: bool = False):
    df = pd.read_parquet(settings.POSTS_CLEAN, columns=["id", "full", "in_scope", "low_info"])
    df = df[df["in_scope"] & ~df["low_info"]]
    texts = df["full"].str.slice(0, 1200).tolist()
    ids = df["id"].tolist()
    model = _st_model()
    t = time.time()
    if model is None:
        print("  sentence-transformers not installed -> TF-IDF/SVD fallback (pip install -r requirements-embed.txt for better quality)")
        Z = _norm(_tfidf_svd(texts))
        method = "tfidf_svd"
    else:
        old_ids, old = [], None
        if settings.EMB_FILE.exists() and not force and (settings.read_json(settings.EMB_META, {}) or {}).get("method") == "st":
            old, old_ids = load()
        have = {i: k for k, i in enumerate(old_ids)}
        todo = [k for k, i in enumerate(ids) if i not in have]
        print(f"  embedding {len(todo):,} new posts ({len(ids) - len(todo):,} cached)")
        dim = model.get_sentence_embedding_dimension()
        Z = np.zeros((len(ids), dim), dtype=np.float32)
        for k, i in enumerate(ids):
            if i in have:
                Z[k] = old[have[i]]
        if todo:
            new = model.encode(["query: " + texts[k] for k in todo], batch_size=64, show_progress_bar=True,
                               normalize_embeddings=True, convert_to_numpy=True)
            Z[todo] = new
        method = "st"
    np.save(settings.EMB_FILE, Z.astype(np.float16))
    settings.EMB_IDS.write_text(json.dumps(ids))
    settings.write_json(settings.EMB_META, {"method": method, "n": len(ids), "dim": int(Z.shape[1]),
                                            "model": settings.engine_cfg()["embed_model"] if method == "st" else "tfidf_svd"})
    print(f"  {len(ids):,} embeddings ({method}, dim {Z.shape[1]}) in {time.time() - t:.0f}s")
