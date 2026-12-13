"""Strategy 1: semantic search with a sentence encoder + FAISS IVF index.

Artifacts: embeddings.npy (N x d, L2-normalised, row = catalogue item),
           faiss.index, semantic.json (model name, nlist, nprobe).
"""
from __future__ import annotations

import json
import os

import faiss
import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_encoder(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


def query_prefix(model_name: str) -> str:
    return BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""


def encode(encoder, texts, batch_size: int = 128) -> np.ndarray:
    emb = encoder.encode(list(texts), batch_size=batch_size, show_progress_bar=len(texts) > 2000,
                         convert_to_numpy=True, normalize_embeddings=True)
    return emb.astype(np.float32)


def choose_nlist(n: int, nlist: int = 256) -> int:
    # FAISS wants roughly >= 39 training points per centroid
    return int(max(1, min(nlist, n // 39)))


def build_ivf(emb: np.ndarray, nlist: int = 256, nprobe: int = 16) -> faiss.Index:
    d = emb.shape[1]
    nlist = choose_nlist(len(emb), nlist)
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(emb)
    index.add(emb)
    index.nprobe = min(nprobe, nlist)
    return index


def train(catalogue, art_dir: str, model_name: str = DEFAULT_MODEL,
          nlist: int = 256, nprobe: int = 16) -> dict:
    os.makedirs(art_dir, exist_ok=True)
    enc = load_encoder(model_name)
    emb = encode(enc, catalogue["document"].tolist())
    index = build_ivf(emb, nlist, nprobe)
    np.save(os.path.join(art_dir, "embeddings.npy"), emb)
    faiss.write_index(index, os.path.join(art_dir, "faiss.index"))
    info = {"model": model_name, "dim": int(emb.shape[1]), "nlist": int(index.nlist),
            "nprobe": int(index.nprobe), "n": int(len(emb))}
    with open(os.path.join(art_dir, "semantic.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("semantic:", info)
    return info


class SemanticSearcher:
    def __init__(self, art_dir: str, encoder=None):
        with open(os.path.join(art_dir, "semantic.json")) as f:
            self.info = json.load(f)
        self.index = faiss.read_index(os.path.join(art_dir, "faiss.index"))
        self.index.nprobe = self.info["nprobe"]
        self.emb = np.load(os.path.join(art_dir, "embeddings.npy"))
        self.encoder = encoder or load_encoder(self.info["model"])
        self.prefix = query_prefix(self.info["model"])

    def embed_queries(self, queries) -> np.ndarray:
        return encode(self.encoder, [self.prefix + q for q in queries])

    def search(self, query: str, k: int = 10):
        q = self.embed_queries([query])
        scores, idx = self.index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]
