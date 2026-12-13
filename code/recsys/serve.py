"""Chapter 5: FastAPI serving layer. All artifacts are loaded into memory once.

Endpoints (same response shape: {"strategy":..., "results":[movie,...]}):
  GET  /search?q=...&k=10            semantic search
  GET  /recommend?user=17&k=10       two-tower, known user
  POST /recommend {"liked":[item,..],"k":10}   two-tower, cold user from liked movies
  GET  /similar?item=42&k=10         item-item neighbours
  GET  /topics                       list topics
  GET  /topics/{id}?offset=0&k=20    browse one topic
  GET  /movies?q=title               title lookup (for the UI)
  GET  /                             web UI
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .data import load
from .itemitem import ItemItem
from .semantic import SemanticSearcher
from .two_tower import TwoTowerRecommender, history_user_features

PROCESSED = os.environ.get("RECSYS_PROCESSED", "data/processed")
ARTIFACTS = os.environ.get("RECSYS_ARTIFACTS", "artifacts")
FRONTEND = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")

app = FastAPI(title="Multi-Strategy Movie Recommender")


@lru_cache(maxsize=1)
def state():
    cat, inter = load(PROCESSED)
    with open(os.path.join(ARTIFACTS, "topics.json")) as f:
        topics = json.load(f)
    return {
        "cat": cat,
        "seen": inter.groupby("user")["item"].apply(set).to_dict(),
        "sem": SemanticSearcher(ARTIFACTS),
        "tt": TwoTowerRecommender(ARTIFACTS),
        "ii": ItemItem(ARTIFACTS),
        "topics": topics,
        "emb": np.load(os.path.join(ARTIFACTS, "embeddings.npy")),
        "n_users": int(inter["user"].max()) + 1,
    }


def movie(i: int, score: float | None = None) -> dict:
    r = state()["cat"].iloc[int(i)]
    return {"item": int(i), "tmdb_id": int(r["tmdbId"]), "title": r["title"],
            "year": None if r["year"] != r["year"] else int(r["year"]),
            "genres": list(r["genres"]), "score": None if score is None else round(float(score), 4),
            "poster_path": r["poster_path"] or None, "overview": r["overview"][:300]}


def topk(scores: np.ndarray, k: int, exclude=()) -> list[tuple[int, float]]:
    s = scores.astype(np.float64).copy()
    if exclude:
        s[list(exclude)] = -np.inf
    idx = np.argpartition(-s, k)[:k]
    idx = idx[np.argsort(-s[idx])]
    return [(int(i), float(s[i])) for i in idx if np.isfinite(s[i])]


@app.get("/")
def index():
    return FileResponse(FRONTEND)


@app.get("/health")
def health():
    s = state()
    return {"movies": len(s["cat"]), "users": s["n_users"], "model": s["sem"].info["model"]}


@app.get("/search")
def search(q: str, k: int = 10):
    res = state()["sem"].search(q, k)
    return {"strategy": "semantic", "query": q, "results": [movie(i, s) for i, s in res]}


@app.get("/recommend")
def recommend_user(user: int, k: int = 10):
    s = state()
    if not 0 <= user < s["n_users"]:
        raise HTTPException(404, "unknown user index")
    uv = s["tt"].user_vectors([user])[0]
    res = topk(s["tt"].bank @ uv, k, s["seen"].get(user, set()))
    return {"strategy": "two_tower", "user": user, "results": [movie(i, sc) for i, sc in res]}


class Liked(BaseModel):
    liked: list[int]
    k: int = 10


@app.post("/recommend")
def recommend_cold(body: Liked):
    s = state()
    if not body.liked:
        raise HTTPException(400, "give at least one liked movie")
    feats = history_user_features(body.liked, [5.0] * len(body.liked), s["cat"], s["emb"], s["tt"].vocab)
    uv = s["tt"].cold_user_vector(feats)[0]
    res = topk(s["tt"].bank @ uv, body.k, set(body.liked))
    return {"strategy": "two_tower_cold", "results": [movie(i, sc) for i, sc in res]}


@app.get("/similar")
def similar(item: int, k: int = 10):
    s = state()
    if not 0 <= item < len(s["cat"]):
        raise HTTPException(404, "unknown item")
    return {"strategy": "item_item", "item": movie(item),
            "results": [movie(i, sc) for i, sc in s["ii"].similar(item, k)]}


@app.get("/topics")
def list_topics():
    return {"topics": [{"id": t["id"], "label": t["label"], "size": t["size"],
                        "exemplars": [movie(i) for i in t["exemplars"][:3]]}
                       for t in state()["topics"]["topics"]]}


@app.get("/topics/{tid}")
def browse_topic(tid: int, offset: int = 0, k: int = 20):
    ts = state()["topics"]["topics"]
    if not 0 <= tid < len(ts):
        raise HTTPException(404, "unknown topic")
    t = ts[tid]
    return {"strategy": "topics", "topic": t["label"],
            "results": [movie(i) for i in t["members"][offset:offset + k]]}


@app.get("/movies")
def find_movie(q: str, k: int = 10):
    cat = state()["cat"]
    hit = cat[cat["title"].str.contains(q, case=False, regex=False)]
    hit = hit.sort_values("vote_count", ascending=False).head(k)
    return {"results": [movie(i) for i in hit["item"]]}
