"""Command line entry point.

  python -m recsys.cli demo-data  --out data/raw_demo
  python -m recsys.cli prepare    --raw data/raw --processed data/processed
  python -m recsys.cli train      --processed data/processed --artifacts artifacts [--model NAME]
  python -m recsys.cli evaluate   --processed data/processed --artifacts artifacts --results results
  python -m recsys.cli all        --raw data/raw ...            (prepare + train + evaluate)
  python -m recsys.cli serve      --processed data/processed --artifacts artifacts
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np


def cmd_prepare(a):
    from .data import prepare
    prepare(a.raw, a.processed)


def cmd_train(a):
    from . import itemitem, semantic, topics, two_tower
    from .data import load
    cat, inter = load(a.processed)
    t = {}
    s = time.time(); semantic.train(cat, a.artifacts, a.model, a.nlist, a.nprobe); t["semantic"] = time.time() - s
    emb = np.load(os.path.join(a.artifacts, "embeddings.npy"))
    s = time.time()
    two_tower.train(cat, inter, emb, a.artifacts, epochs=a.epochs, batch=a.batch, tau=a.tau)
    t["two_tower"] = time.time() - s
    if a.ablation:
        two_tower.train(cat, inter, emb, os.path.join(a.artifacts, "_ablation_no_logq"),
                        epochs=a.epochs, batch=a.batch, tau=a.tau, logq_correction=False)
    s = time.time()
    n_users = int(inter["user"].max()) + 1
    itemitem.train(inter[inter["split"] == "train"], n_users, len(cat), a.artifacts, k=a.k)
    t["item_item"] = time.time() - s
    s = time.time(); topics.train(cat, emb, a.artifacts, k=a.topics); t["topics"] = time.time() - s
    with open(os.path.join(a.artifacts, "train_times.json"), "w") as f:
        json.dump({k: round(v, 1) for k, v in t.items()}, f, indent=2)
    print("training times (s):", {k: round(v, 1) for k, v in t.items()})


def cmd_evaluate(a):
    from . import evaluate as ev
    from .data import load
    from .semantic import SemanticSearcher
    cat, inter = load(a.processed)
    os.makedirs(a.results, exist_ok=True)
    stats_path = os.path.join(a.processed, "stats.json")
    res = {"meta": {"data": a.processed,
                    "stats": json.load(open(stats_path)) if os.path.exists(stats_path) else {}}}
    extra = {}
    abl = os.path.join(a.artifacts, "_ablation_no_logq")
    if os.path.exists(os.path.join(abl, "two_tower.pt")):
        extra["TwoTower (no logQ)"] = abl
    res["personalised"] = ev.personalised(cat, inter, a.artifacts, a.max_users, extra_models=extra)
    if a.ablation:
        res["shrinkage"] = ev.shrinkage_ablation(cat, inter, a.artifacts)
    res["semantic"] = ev.semantic(cat, a.artifacts, SemanticSearcher(a.artifacts))
    res["topics"] = ev.topic_eval(a.artifacts, np.load(os.path.join(a.artifacts, "embeddings.npy")))
    with open(os.path.join(a.results, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    md = ev.to_markdown(res)
    with open(os.path.join(a.results, "results.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


def cmd_demo_data(a):
    from .demo_data import generate
    generate(a.out, a.movies, a.users, a.seed)


def cmd_serve(a):
    import uvicorn
    os.environ["RECSYS_PROCESSED"] = a.processed
    os.environ["RECSYS_ARTIFACTS"] = a.artifacts
    uvicorn.run("recsys.serve:app", host=a.host, port=a.port)


def main():
    p = argparse.ArgumentParser(prog="recsys")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, raw=False):
        if raw:
            sp.add_argument("--raw", default="data/raw")
        sp.add_argument("--processed", default="data/processed")
        sp.add_argument("--artifacts", default="artifacts")
        sp.add_argument("--results", default="results")
        sp.add_argument("--model", default="BAAI/bge-small-en-v1.5")
        sp.add_argument("--nlist", type=int, default=256)
        sp.add_argument("--nprobe", type=int, default=16)
        sp.add_argument("--epochs", type=int, default=20)
        sp.add_argument("--batch", type=int, default=1024)
        sp.add_argument("--tau", type=float, default=0.05)
        sp.add_argument("--k", type=int, default=50)
        sp.add_argument("--topics", type=int, default=8)
        sp.add_argument("--max-users", dest="max_users", type=int, default=5000)
        sp.add_argument("--ablation", action="store_true",
                        help="also run no-logQ two-tower and shrinkage ablations")

    d = sub.add_parser("demo-data"); d.add_argument("--out", default="data/raw_demo")
    d.add_argument("--movies", type=int, default=1500); d.add_argument("--users", type=int, default=3000)
    d.add_argument("--seed", type=int, default=0); d.set_defaults(fn=cmd_demo_data)
    sp = sub.add_parser("prepare"); common(sp, raw=True); sp.set_defaults(fn=cmd_prepare)
    sp = sub.add_parser("train"); common(sp); sp.set_defaults(fn=cmd_train)
    sp = sub.add_parser("evaluate"); common(sp); sp.set_defaults(fn=cmd_evaluate)
    sp = sub.add_parser("all"); common(sp, raw=True)
    sp.set_defaults(fn=lambda a: (cmd_prepare(a), cmd_train(a), cmd_evaluate(a)))
    sp = sub.add_parser("serve"); common(sp)
    sp.add_argument("--host", default="127.0.0.1"); sp.add_argument("--port", type=int, default=8000)
    sp.set_defaults(fn=cmd_serve)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
