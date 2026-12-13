"""Ranking metrics of Section 2.7: Recall@k, Precision@k, nDCG@k, HR@k, MRR,
catalogue coverage and mean popularity of recommended items."""
from __future__ import annotations

import numpy as np


def topk_excluding(scores: np.ndarray, k: int, exclude=None) -> np.ndarray:
    """Indices of the k highest scores in a 1-d array, skipping `exclude`."""
    s = scores.astype(np.float64, copy=True)
    if exclude is not None and len(exclude):
        s[np.asarray(list(exclude), dtype=int)] = -np.inf
    k = min(k, len(s))
    part = np.argpartition(-s, k - 1)[:k]
    return part[np.argsort(-s[part])]


def metrics_for_list(ranked, truth: set, ks) -> dict:
    out = {}
    hits = np.array([1.0 if i in truth else 0.0 for i in ranked])
    for k in ks:
        h = hits[:k]
        n_hit = h.sum()
        out[f"recall@{k}"] = n_hit / len(truth)
        out[f"precision@{k}"] = n_hit / k
        out[f"hr@{k}"] = float(n_hit > 0)
        dcg = (h / np.log2(np.arange(2, len(h) + 2))).sum()
        idcg = (1.0 / np.log2(np.arange(2, min(len(truth), k) + 2))).sum()
        out[f"ndcg@{k}"] = dcg / idcg
    first = np.flatnonzero(hits)
    out["mrr"] = 1.0 / (first[0] + 1) if len(first) else 0.0
    return out


def evaluate_rankings(scores: np.ndarray, users, truth: dict, seen: dict, ks=(10, 50),
                      popularity: np.ndarray | None = None) -> dict:
    """scores: (len(users), n_items). truth/seen: user -> set/array of items."""
    kmax = max(ks)
    acc: dict[str, list] = {}
    recommended = set()
    pops = []
    for row, u in enumerate(users):
        ranked = topk_excluding(scores[row], kmax, seen.get(u))
        recommended.update(ranked[:min(ks)].tolist())
        if popularity is not None:
            pops.append(popularity[ranked[:min(ks)]].mean())
        for name, val in metrics_for_list(ranked, truth[u], ks).items():
            acc.setdefault(name, []).append(val)
    res = {k: float(np.mean(v)) for k, v in acc.items()}
    res["coverage@%d" % min(ks)] = len(recommended) / scores.shape[1]
    if popularity is not None:
        res["mean_pop_rank@%d" % min(ks)] = float(np.mean(pops))
    res["n_users"] = len(users)
    return res
