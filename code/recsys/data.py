"""Chapter 3: clean and merge TheMoviesDataset, build documents, split by time.

Outputs (in processed dir):
  catalogue.parquet     one row per movie, contiguous index `item`
  interactions.parquet  one row per rating: user, item, rating, timestamp, split
"""
from __future__ import annotations

import argparse
import ast
import json
import os

import numpy as np
import pandas as pd


def _names(cell) -> list[str]:
    """Parse a stringified list of {'id':..,'name':..} dicts safely."""
    if not isinstance(cell, str) or not cell.startswith("["):
        return []
    try:
        return [d["name"] for d in ast.literal_eval(cell) if isinstance(d, dict) and "name" in d]
    except (ValueError, SyntaxError):
        return []


def make_document(row) -> str:
    parts = [f"Title: {row['title']}."]
    if row["genres"]:
        parts.append(f"Genres: {', '.join(row['genres'])}.")
    if isinstance(row["overview"], str) and row["overview"]:
        parts.append(f"Overview: {row['overview']}")
    if row["keywords"]:
        parts.append(f"Keywords: {', '.join(row['keywords'])}.")
    return " ".join(parts)


def prepare(raw_dir: str, out_dir: str, n_test: int = 1, n_val: int = 1,
            min_user_ratings: int = 3) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    meta = pd.read_csv(os.path.join(raw_dir, "movies_metadata.csv"), low_memory=False)
    kw = pd.read_csv(os.path.join(raw_dir, "keywords.csv"))
    links = pd.read_csv(os.path.join(raw_dir, "links.csv"))
    ratings = pd.read_csv(os.path.join(raw_dir, "ratings.csv"))

    # 1. type-safe ids
    meta["tmdbId"] = pd.to_numeric(meta["id"], errors="coerce")
    meta = meta.dropna(subset=["tmdbId", "title"])
    meta["tmdbId"] = meta["tmdbId"].astype(np.int64)
    # 2. JSON-like fields
    meta["genres"] = meta["genres"].map(_names)
    kw["tmdbId"] = pd.to_numeric(kw["id"], errors="coerce")
    kw = kw.dropna(subset=["tmdbId"])
    kw["tmdbId"] = kw["tmdbId"].astype(np.int64)
    kw["keywords"] = kw["keywords"].map(_names)
    kw = kw.groupby("tmdbId")["keywords"].first().reset_index()
    # 3. de-duplicate, keep most complete record
    meta["_completeness"] = meta.notna().sum(axis=1)
    meta = meta.sort_values("_completeness", ascending=False).drop_duplicates("tmdbId")
    # 4. join
    cat = meta.merge(kw, on="tmdbId", how="left")
    cat["keywords"] = cat["keywords"].map(lambda x: x if isinstance(x, list) else [])
    links = links.dropna(subset=["tmdbId"])
    links["tmdbId"] = links["tmdbId"].astype(np.int64)
    ratings = ratings.merge(links[["movieId", "tmdbId"]], on="movieId", how="inner")
    ratings = ratings[ratings["tmdbId"].isin(cat["tmdbId"])]
    # keep only movies that exist; catalogue keeps unrated movies too (cold start)
    cat["year"] = pd.to_datetime(cat["release_date"], errors="coerce").dt.year
    cat["vote_count"] = pd.to_numeric(cat.get("vote_count"), errors="coerce").fillna(0)
    cat["overview"] = cat["overview"].fillna("")
    cat["poster_path"] = cat.get("poster_path", pd.Series(dtype=str)).fillna("")
    cat = cat.sort_values("tmdbId").reset_index(drop=True)
    # 5. contiguous indices
    cat["item"] = np.arange(len(cat))
    item_of = dict(zip(cat["tmdbId"], cat["item"]))
    ratings["item"] = ratings["tmdbId"].map(item_of)
    counts = ratings.groupby("userId").size()
    ratings = ratings[ratings["userId"].isin(counts[counts >= min_user_ratings].index)]
    users = np.sort(ratings["userId"].unique())
    ratings["user"] = ratings["userId"].map(dict(zip(users, range(len(users)))))
    cat["n_ratings"] = cat["item"].map(ratings.groupby("item").size()).fillna(0).astype(int)
    cat["document"] = cat.apply(make_document, axis=1)

    # time-based leave-last-out split per user
    ratings = ratings.sort_values(["user", "timestamp"], kind="stable")
    pos_from_end = ratings.groupby("user").cumcount(ascending=False)
    ratings["split"] = np.where(pos_from_end < n_test, "test",
                                np.where(pos_from_end < n_test + n_val, "val", "train"))

    # 6. persist
    keep = ["item", "tmdbId", "title", "year", "genres", "keywords", "overview", "document",
            "vote_count", "n_ratings", "poster_path"]
    cat[keep].to_parquet(os.path.join(out_dir, "catalogue.parquet"), index=False)
    inter = ratings[["user", "item", "rating", "timestamp", "split"]].reset_index(drop=True)
    inter.to_parquet(os.path.join(out_dir, "interactions.parquet"), index=False)

    n_u, n_i, n_r = len(users), len(cat), len(inter)
    stats = {"users": n_u, "movies": n_i, "ratings": n_r,
             "density_percent": 100.0 * n_r / (n_u * n_i),
             "split_counts": inter["split"].value_counts().to_dict()}
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    return stats


def load(processed_dir: str):
    cat = pd.read_parquet(os.path.join(processed_dir, "catalogue.parquet"))
    inter = pd.read_parquet(os.path.join(processed_dir, "interactions.parquet"))
    return cat, inter


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    prepare(a.raw, a.out)
