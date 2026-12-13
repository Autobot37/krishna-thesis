"""Strategy 2: two-tower model trained with in-batch sampled softmax and
logQ (sampling-bias) correction, following Yi et al. (2019).

User features : id embedding + genre histogram + rating stats + mean content
                embedding of the user's training history.
Movie features: id embedding + content (text) embedding + genre multi-hot +
                log-popularity.
Both towers: MLP (2 hidden ReLU layers) -> 64-d -> L2 normalisation.

Artifacts: two_tower.pt, item_bank.npy (N x 64), two_tower.json
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import evaluate_rankings


# ---------------------------------------------------------------- features
def genre_vocab(catalogue) -> list[str]:
    return sorted({g for gs in catalogue["genres"] for g in gs})


def item_features(catalogue, content_emb: np.ndarray, vocab: list[str]) -> np.ndarray:
    gi = {g: j for j, g in enumerate(vocab)}
    multi = np.zeros((len(catalogue), len(vocab)), np.float32)
    for r, gs in enumerate(catalogue["genres"]):
        for g in gs:
            multi[r, gi[g]] = 1.0
    pop = np.log1p(catalogue["n_ratings"].to_numpy(np.float32))[:, None]
    pop = pop / max(pop.max(), 1.0)
    return np.hstack([content_emb, multi, pop]).astype(np.float32)


def user_features(n_users: int, train, catalogue, content_emb, vocab) -> np.ndarray:
    """Features from the *training* history only (no leakage)."""
    d = content_emb.shape[1]
    gi = {g: j for j, g in enumerate(vocab)}
    item_genres = np.zeros((len(catalogue), len(vocab)), np.float32)
    for r, gs in enumerate(catalogue["genres"]):
        for g in gs:
            item_genres[r, gi[g]] = 1.0
    u = train["user"].to_numpy()
    i = train["item"].to_numpy()
    w = (train["rating"].to_numpy(np.float32) - 2.5) / 2.5   # liked > 0, disliked < 0
    cnt = np.bincount(u, minlength=n_users).astype(np.float32)[:, None]
    safe = np.maximum(cnt, 1)
    mean_content = np.zeros((n_users, d), np.float32)
    np.add.at(mean_content, u, content_emb[i] * w[:, None])
    mean_content /= safe
    hist = np.zeros((n_users, len(vocab)), np.float32)
    np.add.at(hist, u, item_genres[i])
    hist /= safe
    mean_r = np.bincount(u, weights=train["rating"].to_numpy(), minlength=n_users)[:, None] / safe
    stats = np.hstack([np.log1p(cnt) / 6.0, mean_r / 5.0]).astype(np.float32)
    return np.hstack([mean_content, hist, stats]).astype(np.float32)


def history_user_features(items, ratings, catalogue, content_emb, vocab) -> np.ndarray:
    """Features for a user who is not in the training set (cold start)."""
    import pandas as pd
    df = pd.DataFrame({"user": 0, "item": items, "rating": ratings})
    return user_features(1, df, catalogue, content_emb, vocab)


# ---------------------------------------------------------------- model
class Tower(nn.Module):
    def __init__(self, n_ids: int, feat_dim: int, id_dim: int = 32, hidden=(256, 128), out=64,
                 dropout: float = 0.1):
        super().__init__()
        self.id_emb = nn.Embedding(n_ids + 1, id_dim)   # index 0 = unknown / cold
        nn.init.normal_(self.id_emb.weight, std=0.01)
        layers, d = [], feat_dim + id_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, out))
        self.mlp = nn.Sequential(*layers)

    def forward(self, ids, feats):
        x = torch.cat([self.id_emb(ids), feats], dim=1)
        return F.normalize(self.mlp(x), dim=1)


class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, user_dim, item_dim, out=64):
        super().__init__()
        self.user = Tower(n_users, user_dim, out=out)
        self.item = Tower(n_items, item_dim, out=out)


def corrected_softmax_loss(u, v, log_q, tau: float):
    """In-batch sampled softmax with logQ correction.
    u, v: (B, d) normalised; row b of v is the positive for row b of u.
    log_q: (B,) log sampling probability of each in-batch item."""
    logits = (u @ v.T) / tau - log_q[None, :]
    labels = torch.arange(len(u), device=u.device)
    return F.cross_entropy(logits, labels)


# ---------------------------------------------------------------- train / infer
def _item_bank(model, item_feat_t, batch=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(item_feat_t), batch):
            ids = torch.arange(s, min(s + batch, len(item_feat_t))) + 1
            out.append(model.item(ids, item_feat_t[s:s + batch]))
    return torch.cat(out).numpy()


def _user_vecs(model, users, user_feat_t):
    model.eval()
    with torch.no_grad():
        ids = torch.as_tensor(users) + 1
        return model.user(ids, user_feat_t[users]).numpy()


def recommend_scores(user_vecs: np.ndarray, bank: np.ndarray) -> np.ndarray:
    return user_vecs @ bank.T


def train(catalogue, inter, content_emb: np.ndarray, art_dir: str, epochs: int = 20,
          batch: int = 1024, lr: float = 2e-3, tau: float = 0.05, min_rating: float = 3.5,
          patience: int = 3, seed: int = 0, eval_users: int = 2000,
          logq_correction: bool = True) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(art_dir, exist_ok=True)
    n_users = int(inter["user"].max()) + 1
    n_items = len(catalogue)
    vocab = genre_vocab(catalogue)
    train_df = inter[inter["split"] == "train"]
    val_df = inter[inter["split"] == "val"]

    uf = torch.from_numpy(user_features(n_users, train_df, catalogue, content_emb, vocab))
    itf = torch.from_numpy(item_features(catalogue, content_emb, vocab))
    model = TwoTower(n_users, n_items, uf.shape[1], itf.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)

    pos = train_df[train_df["rating"] >= min_rating]
    pu = pos["user"].to_numpy()
    pi = pos["item"].to_numpy()
    freq = np.bincount(pi, minlength=n_items).astype(np.float64)
    q = freq / freq.sum()                        # sampling probability p(j)
    log_q_all = torch.from_numpy(np.log(np.maximum(q, 1e-12)).astype(np.float32))
    if not logq_correction:                      # ablation: plain in-batch softmax
        log_q_all = torch.zeros_like(log_q_all)

    seen = train_df.groupby("user")["item"].apply(np.asarray).to_dict()
    val_users = val_df["user"].unique()
    if len(val_users) > eval_users:
        val_users = rng.choice(val_users, eval_users, replace=False)
    val_truth = val_df[val_df["user"].isin(val_users)].groupby("user")["item"].apply(set).to_dict()

    best, best_state, bad, history = -1.0, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(pu))
        tot, t0 = 0.0, time.time()
        for s in range(0, len(perm), batch):
            b = perm[s:s + batch]
            ub = torch.from_numpy(pu[b]); ib = torch.from_numpy(pi[b])
            u = model.user(ub + 1, uf[ub])
            v = model.item(ib + 1, itf[ib])
            loss = corrected_softmax_loss(u, v, log_q_all[ib], tau)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        bank = _item_bank(model, itf)
        uv = _user_vecs(model, np.asarray(list(val_truth)), uf)
        scores = recommend_scores(uv, bank)
        m = evaluate_rankings(scores, list(val_truth), val_truth, seen, ks=(50,))
        history.append({"epoch": ep + 1, "loss": tot / len(perm), "val_recall@50": m["recall@50"],
                        "sec": round(time.time() - t0, 1)})
        print(f"two-tower epoch {ep+1}: loss={tot/len(perm):.4f} val recall@50={m['recall@50']:.4f}")
        if m["recall@50"] > best:
            best, bad = m["recall@50"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    bank = _item_bank(model, itf)
    torch.save({"state": model.state_dict(), "n_users": n_users, "n_items": n_items,
                "user_dim": uf.shape[1], "item_dim": itf.shape[1], "vocab": vocab},
               os.path.join(art_dir, "two_tower.pt"))
    np.save(os.path.join(art_dir, "item_bank.npy"), bank)
    np.save(os.path.join(art_dir, "user_features.npy"), uf.numpy())
    info = {"best_val_recall@50": best, "tau": tau, "logq_correction": logq_correction,
            "history": history}
    with open(os.path.join(art_dir, "two_tower.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


class TwoTowerRecommender:
    def __init__(self, art_dir: str):
        ck = torch.load(os.path.join(art_dir, "two_tower.pt"), weights_only=False)
        self.model = TwoTower(ck["n_users"], ck["n_items"], ck["user_dim"], ck["item_dim"])
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.vocab = ck["vocab"]
        self.bank = np.load(os.path.join(art_dir, "item_bank.npy"))
        self.user_feat = torch.from_numpy(np.load(os.path.join(art_dir, "user_features.npy")))
        self.n_users = ck["n_users"]

    def user_vectors(self, users) -> np.ndarray:
        return _user_vecs(self.model, np.asarray(users), self.user_feat)

    def cold_user_vector(self, feats: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model.user(torch.zeros(1, dtype=torch.long), torch.from_numpy(feats)).numpy()
