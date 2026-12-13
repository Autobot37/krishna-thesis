"""Chapter 6 experiments.

1. Personalised strategies on the time-based test split:
   Random, MostPopular, Item-Item (vote), Two-Tower, Two-Tower without the
   logQ correction (ablation, if trained). Recall/nDCG/HR@{10,50}, MRR,
   coverage, mean popularity of recommendations.
2. Semantic search: keyword self-retrieval (query = a movie's keywords,
   target = that movie) with Recall@k and MRR; IVF recall vs exact search
   while varying nprobe; query latency.
3. Shrinkage ablation for item-item (lambda in {0, 10, 50}).
4. Topics: K sweep (inertia, silhouette) and genre purity.

Writes results/results.json and results/results.md.
"""
from __future__ import annotations

import json
import os
import time

import faiss
import numpy as np

from . import itemitem, topics
from .itemitem import ItemItem
from .metrics import evaluate_rankings, metrics_for_list
from .two_tower import TwoTowerRecommender


def _test_setup(inter, max_users: int, seed: int):
    rng = np.random.default_rng(seed)
    hist = inter[inter["split"] != "test"]
    test = inter[inter["split"] == "test"]
    users = test["user"].unique()
    if len(users) > max_users:
        users = rng.choice(users, max_users, replace=False)
    users = np.sort(users)
    truth = test[test["user"].isin(users)].groupby("user")["item"].apply(set).to_dict()
    seen = hist.groupby("user")["item"].apply(np.asarray).to_dict()
    return users, truth, seen, hist


def _batched(score_fn, users, truth, seen, pop_rank, batch=500):
    parts = []
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        parts.append((ub, score_fn(ub)))
    # merge by evaluating each chunk then weighting by size
    agg, n = {}, 0
    for ub, sc in parts:
        r = evaluate_rankings(sc, list(ub), truth, seen, popularity=pop_rank)
        for k, v in r.items():
            if k == "n_users" or k.startswith("coverage"):
                continue
            agg[k] = agg.get(k, 0.0) + v * len(ub)
        n += len(ub)
    res = {k: v / n for k, v in agg.items()}
    # coverage over all users together
    recommended = set()
    for ub, sc in parts:
        for row, u in enumerate(ub):
            s = sc[row].astype(np.float64)
            s[seen.get(u, [])] = -np.inf
            recommended.update(np.argpartition(-s, 9)[:10].tolist())
    res["coverage@10"] = len(recommended) / parts[0][1].shape[1]
    res["n_users"] = n
    return res


def personalised(cat, inter, art_dir, max_users=5000, seed=0, extra_models=None):
    n_items = len(cat)
    users, truth, seen, hist = _test_setup(inter, max_users, seed)
    train = inter[inter["split"] == "train"]
    pop = np.bincount(train["item"], minlength=n_items).astype(np.float64)
    pop_rank = np.empty(n_items); pop_rank[np.argsort(-pop)] = np.arange(1, n_items + 1)
    rng = np.random.default_rng(seed)
    results = {}

    results["Random"] = _batched(lambda ub: rng.random((len(ub), n_items)), users, truth, seen, pop_rank)
    results["MostPopular"] = _batched(lambda ub: np.tile(pop, (len(ub), 1)), users, truth, seen, pop_rank)

    ii = ItemItem(art_dir)
    by_user = hist.groupby("user")
    def ii_scores(ub, mode="rank"):
        out = np.empty((len(ub), n_items))
        for r, u in enumerate(ub):
            g = by_user.get_group(u)
            s = ii.score_user(g["item"].to_numpy(), g["rating"].to_numpy(), mode=mode)
            s[~np.isfinite(s)] = -1e9 + pop[~np.isfinite(s)] * 1e-6   # fall back to popularity
            out[r] = s
        return out
    results["ItemItem"] = _batched(ii_scores, users, truth, seen, pop_rank)
    results["ItemItem (avg vote)"] = _batched(lambda ub: ii_scores(ub, "predict"), users, truth,
                                              seen, pop_rank)

    tt = TwoTowerRecommender(art_dir)
    results["TwoTower"] = _batched(lambda ub: tt.user_vectors(ub) @ tt.bank.T, users, truth, seen, pop_rank)

    for name, d in (extra_models or {}).items():
        m = TwoTowerRecommender(d)
        results[name] = _batched(lambda ub, m=m: m.user_vectors(ub) @ m.bank.T, users, truth, seen, pop_rank)
    return results


def shrinkage_ablation(cat, inter, art_dir, lambdas=(0.0, 10.0, 50.0), max_users=2000, seed=0):
    n_items = len(cat)
    n_users = int(inter["user"].max()) + 1
    users, truth, seen, hist = _test_setup(inter, max_users, seed)
    train = inter[inter["split"] == "train"]
    pop = np.bincount(train["item"], minlength=n_items).astype(np.float64)
    by_user = hist.groupby("user")
    out = {}
    for lam in lambdas:
        d = os.path.join(art_dir, f"_ablation_shrink_{int(lam)}")
        itemitem.train(train, n_users, n_items, d, shrink=lam)
        ii = ItemItem(d)
        def sc(ub):
            o = np.empty((len(ub), n_items))
            for r, u in enumerate(ub):
                g = by_user.get_group(u)
                s = ii.score_user(g["item"].to_numpy(), g["rating"].to_numpy())
                s[~np.isfinite(s)] = -1e9 + pop[~np.isfinite(s)] * 1e-6
                o[r] = s
            return o
        out[f"lambda={lam:g}"] = _batched(sc, users, truth, seen, None)
    return out


def semantic(cat, art_dir, searcher, n_queries=1000, seed=0, nprobes=(1, 2, 4, 8, 16, 32, 64)):
    rng = np.random.default_rng(seed)
    has_kw = np.flatnonzero(cat["keywords"].map(len).to_numpy() >= 2)
    pick = rng.choice(has_kw, min(n_queries, len(has_kw)), replace=False)
    queries = [" ".join(cat["keywords"].iloc[i]) for i in pick]
    t0 = time.time()
    Q = searcher.embed_queries(queries)
    enc_ms = 1000 * (time.time() - t0) / len(queries)
    emb = searcher.emb
    exact = faiss.IndexFlatIP(emb.shape[1]); exact.add(emb)
    _, ex_idx = exact.search(Q, 10)

    # self-retrieval with exact search
    acc = {}
    _, idx100 = exact.search(Q, 100)
    for row, target in enumerate(pick):
        for k, v in metrics_for_list(idx100[row], {int(target)}, (1, 10, 100)).items():
            if k.startswith(("recall", "mrr")):
                acc.setdefault(k, []).append(v)
    self_ret = {k: float(np.mean(v)) for k, v in acc.items()}

    ivf = searcher.index
    sweep = []
    for p in nprobes:
        if p > ivf.nlist:
            continue
        ivf.nprobe = p
        t0 = time.time()
        _, iv_idx = ivf.search(Q, 10)
        ms = 1000 * (time.time() - t0) / len(Q)
        overlap = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(iv_idx, ex_idx)])
        sweep.append({"nprobe": p, "recall_vs_exact@10": float(overlap), "search_ms": ms,
                      "fraction_scanned": p / ivf.nlist})
    ivf.nprobe = searcher.info["nprobe"]
    return {"keyword_self_retrieval": self_ret, "ivf_sweep": sweep,
            "query_encode_ms": enc_ms, "nlist": int(ivf.nlist), "n_queries": len(queries)}


def topic_eval(art_dir, emb, ks=(4, 6, 8, 10, 12, 16)):
    out = {"k_sweep": topics.sweep_k(emb, ks)}
    path = os.path.join(art_dir, "topics.json")
    if os.path.exists(path):
        with open(path) as f:
            t = json.load(f)
        out["deployed"] = [{"label": x["label"], "size": x["size"],
                            "genre_purity": x["genre_purity"]} for x in t["topics"]]
    return out


def to_markdown(res: dict) -> str:
    lines = ["# Experiment results", ""]
    if "meta" in res:
        lines += [f"Data: `{res['meta']['data']}` — {res['meta']['stats']}", ""]
    if "personalised" in res:
        cols = ["recall@10", "ndcg@10", "hr@10", "recall@50", "ndcg@50", "mrr", "coverage@10",
                "mean_pop_rank@10"]
        lines += ["## Personalised recommendation (test split)", "",
                  "| Model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for m, r in res["personalised"].items():
            lines.append(f"| {m} | " + " | ".join(
                f"{r[c]:.4f}" if c in r and c != "mean_pop_rank@10" else
                (f"{r[c]:.0f}" if c in r else "-") for c in cols) + " |")
        lines.append("")
    if "shrinkage" in res:
        lines += ["## Item-item shrinkage ablation", "", "| lambda | recall@10 | ndcg@10 | recall@50 |",
                  "|---|---|---|---|"]
        for m, r in res["shrinkage"].items():
            lines.append(f"| {m} | {r['recall@10']:.4f} | {r['ndcg@10']:.4f} | {r['recall@50']:.4f} |")
        lines.append("")
    if "semantic" in res:
        s = res["semantic"]
        lines += ["## Semantic search", "", "Keyword self-retrieval (exact search): " +
                  ", ".join(f"{k}={v:.4f}" for k, v in s["keyword_self_retrieval"].items()),
                  "", f"Query encoding: {s['query_encode_ms']:.2f} ms/query; nlist={s['nlist']}", "",
                  "| nprobe | fraction scanned | recall vs exact@10 | search ms/query |", "|---|---|---|---|"]
        for r in s["ivf_sweep"]:
            lines.append(f"| {r['nprobe']} | {r['fraction_scanned']:.3f} | {r['recall_vs_exact@10']:.4f} | {r['search_ms']:.4f} |")
        lines.append("")
    if "topics" in res:
        lines += ["## Topics", "", "| K | inertia | silhouette |", "|---|---|---|"]
        for r in res["topics"]["k_sweep"]:
            lines.append(f"| {r['k']} | {r['inertia']:.1f} | {r['silhouette']:.4f} |")
        if "deployed" in res["topics"]:
            lines += ["", "Deployed K=8 topics:", ""]
            for t in res["topics"]["deployed"]:
                lines.append(f"- {t['label']} — {t['size']} movies, genre purity {t['genre_purity']:.2f}")
        lines.append("")
    return "\n".join(lines)
