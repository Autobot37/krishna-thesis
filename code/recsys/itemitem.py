"""Strategy 3: item-item collaborative filtering.

sim(i,j)   = cosine of user-mean-centred rating columns           (Eq. itemcos)
sim~(i,j)  = sim(i,j) * n_ij / (n_ij + lambda),  lambda = 10       (Eq. shrink)
score(u,i) = sum_j sim~(i,j) r_uj / sum_j |sim~(i,j)|              (Eq. aggregate)

Computed in column blocks with sparse products, so the dense N x N matrix is
never held in memory. Artifact: similarity.npz (neighbour ids and scores).
"""
from __future__ import annotations

import os

import numpy as np
import scipy.sparse as sp


def rating_matrix(train, n_users: int, n_items: int, center: bool = True):
    u = train["user"].to_numpy()
    i = train["item"].to_numpy()
    r = train["rating"].to_numpy(np.float32)
    if center:
        mean = np.bincount(u, weights=r, minlength=n_users) / np.maximum(
            np.bincount(u, minlength=n_users), 1)
        r = r - mean[u].astype(np.float32)
    R = sp.csr_matrix((r, (u, i)), shape=(n_users, n_items), dtype=np.float32)
    B = sp.csr_matrix((np.ones_like(r), (u, i)), shape=(n_users, n_items), dtype=np.float32)
    return R, B


def train(train_df, n_users: int, n_items: int, art_dir: str, k: int = 50,
          shrink: float = 10.0, block: int = 1024) -> dict:
    os.makedirs(art_dir, exist_ok=True)
    R, B = rating_matrix(train_df, n_users, n_items)
    Rc, Bc = R.tocsc(), B.tocsc()
    norms = np.sqrt(np.asarray(Rc.multiply(Rc).sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    RT = Rc.T.tocsr()
    BT = Bc.T.tocsr()
    k = min(k, n_items - 1)
    nbr = np.zeros((n_items, k), np.int32)
    val = np.zeros((n_items, k), np.float32)
    for s in range(0, n_items, block):
        e = min(s + block, n_items)
        dots = (RT[s:e] @ Rc).toarray()              # (b, N) numerators
        co = (BT[s:e] @ Bc).toarray()                # (b, N) shared raters n_ij
        sim = dots / (norms[s:e, None] * norms[None, :])
        sim *= co / (co + shrink)
        sim[np.arange(e - s), np.arange(s, e)] = -np.inf    # no self-similarity
        sim[co == 0] = -np.inf
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        tv = np.take_along_axis(sim, top, axis=1)
        order = np.argsort(-tv, axis=1)
        nbr[s:e] = np.take_along_axis(top, order, axis=1)
        val[s:e] = np.take_along_axis(tv, order, axis=1)
    val[~np.isfinite(val)] = 0.0
    np.savez_compressed(os.path.join(art_dir, "similarity.npz"), nbr=nbr, val=val,
                        k=k, shrink=shrink)
    print(f"item-item: top-{k} neighbours for {n_items} items")
    return {"k": k, "shrink": shrink}


class ItemItem:
    def __init__(self, art_dir: str):
        z = np.load(os.path.join(art_dir, "similarity.npz"))
        self.nbr, self.val = z["nbr"], z["val"]
        self.n_items = len(self.nbr)

    def similar(self, item: int, k: int = 10):
        out = [(int(j), float(s)) for j, s in zip(self.nbr[item], self.val[item]) if s > 0]
        return out[:k]

    def score_user(self, items, ratings, mode: str = "rank") -> np.ndarray:
        """Similarity-weighted vote over the user's rated neighbours, for every item.

        mode="predict": Eq. (aggregate), a normalised weighted average, i.e. a
                        predicted star rating (sum sim*r / sum |sim|).
        mode="rank":    the un-normalised sum of sim * (r - user mean). Used for
                        top-N lists: the normalised average lets an item with a
                        single strong neighbour beat items backed by many, which
                        ranks poorly (see results: shrinkage / item-item rows).
        Votes are pushed from each rated item to its stored top-K neighbours."""
        items = np.asarray(items, int)
        r = np.asarray(ratings, np.float32)
        mu = float(r.mean()) if len(r) else 0.0
        rc = r - mu
        num = np.zeros(self.n_items, np.float64)
        den = np.zeros(self.n_items, np.float64)
        for j, rj in zip(items, rc):
            nb, s = self.nbr[j], self.val[j]
            m = s > 0
            np.add.at(num, nb[m], s[m] * rj)
            np.add.at(den, nb[m], np.abs(s[m]))
        if mode == "predict":
            return np.where(den > 0, num / np.maximum(den, 1e-12) + mu, -np.inf)
        return np.where(den > 0, num, -np.inf)
