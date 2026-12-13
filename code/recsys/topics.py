"""Strategy 4: K-means topics over the semantic embeddings.

Lloyd's algorithm with k-means++ seeding (scikit-learn). K is chosen with the
elbow (inertia) and silhouette diagnostics; the deployed system uses K=8.
Artifact: topics.json (centroids not needed at serving; labels + members).
"""
from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

# torch and scikit-learn both ship OpenMP; on Windows they can fight over
# threads and make K-means extremely slow. A small fixed pool avoids it.
_THREADS = 4


def sweep_k(emb: np.ndarray, ks=(4, 6, 8, 10, 12, 16), sample: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), min(sample, len(emb)), replace=False)
    out = []
    for k in ks:
        if k >= len(idx):
            continue
        with threadpool_limits(_THREADS):
            km = KMeans(n_clusters=k, init="k-means++", n_init=4, random_state=seed).fit(emb)
        sil = silhouette_score(emb[idx], km.labels_[idx], metric="euclidean")
        out.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
        print(f"topics K={k}: inertia={km.inertia_:.1f} silhouette={sil:.4f}")
    return out


def genre_purity(labels: np.ndarray, genres, k: int) -> list[float]:
    """Share of members whose *first* genre is the cluster's most common one."""
    out = []
    for c in range(k):
        members = [genres[i][0] for i in np.flatnonzero(labels == c) if len(genres[i])]
        out.append(Counter(members).most_common(1)[0][1] / len(members) if members else 0.0)
    return out


def train(catalogue, emb: np.ndarray, art_dir: str, k: int = 8, seed: int = 0) -> dict:
    os.makedirs(art_dir, exist_ok=True)
    with threadpool_limits(_THREADS):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed).fit(emb)
    labels = km.labels_
    genres = catalogue["genres"].tolist()
    topics = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        gc = Counter(g for i in members for g in genres[i])
        kc = Counter(w for i in members for w in catalogue["keywords"].iloc[i])
        # exemplars: closest to centroid, preferring well-known titles
        d = ((emb[members] - km.cluster_centers_[c]) ** 2).sum(1)
        pop = catalogue["vote_count"].to_numpy()[members]
        order = members[np.lexsort((-pop, np.round(d, 2)))]
        top_genres = [g for g, _ in gc.most_common(3)]
        topics.append({
            "id": c,
            "label": " / ".join(top_genres) if top_genres else f"Topic {c}",
            "size": int(len(members)),
            "top_genres": gc.most_common(5),
            "top_keywords": kc.most_common(8),
            "exemplars": [int(i) for i in order[:5]],
            # browse order: most popular first
            "members": [int(i) for i in members[np.argsort(-pop)]],
        })
    purity = genre_purity(labels, genres, k)
    for t, p in zip(topics, purity):
        t["genre_purity"] = p
    with open(os.path.join(art_dir, "topics.json"), "w") as f:
        json.dump({"k": k, "inertia": float(km.inertia_), "topics": topics,
                   "labels": labels.tolist()}, f)
    for t in topics:
        print(f"topic {t['id']}: {t['label']} ({t['size']} movies, purity {t['genre_purity']:.2f})")
    return {"k": k, "purity": purity}
