# Code: Multi-Strategy Movie Recommender

Implementation of the system described in the thesis: data pipeline, the four
strategies, the evaluation experiments, a FastAPI server, a web demo and a
Modal deployment.

| Thesis chapter | Code |
|---|---|
| 3 Dataset and pre-processing | `recsys/data.py` |
| 4 Semantic search (BGE + FAISS IVF) | `recsys/semantic.py` |
| 4 Two-tower model (in-batch softmax + logQ correction) | `recsys/two_tower.py` |
| 4 Item–item similarity with shrinkage | `recsys/itemitem.py` |
| 4 K-means topics | `recsys/topics.py` |
| 2.7 / 6 Metrics and experiments | `recsys/metrics.py`, `recsys/evaluate.py` |
| 5 Serving layer and web UI | `recsys/serve.py`, `frontend/index.html`, `modal_app.py` |

## Setup

```
pip install -r requirements.txt
```

Python 3.10+. A GPU is optional (only speeds up the text encoder).

## 1. Quick demo (synthetic data, ~3 minutes on a laptop)

The real dataset is large, so there is a generator that writes a small fake
dataset in exactly the same CSV format. Use it to check that everything runs.

```
python -m recsys.cli demo-data --out data/raw_demo
python -m recsys.cli all --raw data/raw_demo --processed data/processed_demo --artifacts artifacts_demo --results results_demo --ablation
python -m recsys.cli serve --processed data/processed_demo --artifacts artifacts_demo
```

Then open http://127.0.0.1:8000. Numbers from the synthetic data are only a
smoke test — **do not report them in the thesis**.

## 2. Real experiments (TheMoviesDataset)

1. Download "The Movies Dataset" from Kaggle (rounakbanik/the-movies-dataset)
   and put `movies_metadata.csv`, `keywords.csv`, `links.csv` and
   `ratings.csv` in `data/raw/`.
2. Run the full pipeline (prepare → train → evaluate):

```
python -m recsys.cli all --raw data/raw --processed data/processed --artifacts artifacts --results results --ablation
```

This writes `results/results.md` and `results/results.json` with:

- **Personalised recommendation** on the time-based test split: Random,
  MostPopular, Item–Item, Two-Tower and Two-Tower without the logQ
  correction — Recall@10/50, nDCG@10/50, HR@10, MRR, catalogue coverage and
  mean popularity rank of recommended movies.
- **Item–item shrinkage ablation** (λ = 0, 10, 50).
- **Semantic search**: keyword self-retrieval (Recall@1/10/100, MRR) and the
  IVF speed/recall trade-off for nprobe = 1…64 compared with exact search.
- **Topics**: inertia and silhouette for K = 4…16, and genre purity of the
  deployed K = 8 topics.

Rough cost on the full data (26M ratings): preparing ~5 min and 6–8 GB RAM;
encoding 45k documents ~3 min on a GPU or ~20–30 min on a CPU; two-tower
training a few minutes per epoch on CPU. Use `--max-users` to evaluate on a
sample of test users (default 5000).

Useful options: `--model` (encoder, default `BAAI/bge-small-en-v1.5`),
`--nlist 256 --nprobe 16`, `--epochs`, `--tau 0.05`, `--k 50` (neighbours),
`--topics 8`.

Each step can also run on its own: `prepare`, `train`, `evaluate`, `serve`.

## 3. API

| Endpoint | Strategy |
|---|---|
| `GET /search?q=heist gone wrong&k=10` | semantic search |
| `GET /recommend?user=17&k=10` | two-tower, known user |
| `POST /recommend {"liked":[12,40],"k":10}` | two-tower for a new user from liked movies |
| `GET /similar?item=42&k=10` | item–item neighbours |
| `GET /topics`, `GET /topics/3?offset=0&k=20` | topic browsing |
| `GET /movies?q=title` | title lookup |

All return a list of movies with `item`, `tmdb_id`, `title`, `year`,
`genres`, `score`, `poster_path` and `overview`. Posters load directly from
the TMDB image CDN.

## 4. Deploy on Modal

```
pip install modal && modal setup
modal volume create recsys-artifacts
modal volume put recsys-artifacts data/processed /processed
modal volume put recsys-artifacts artifacts /artifacts
modal deploy modal_app.py
```

`modal run modal_app.py::train_remote` runs the whole pipeline on a cloud GPU
instead (upload the raw CSVs to `/raw` in the volume first).

## Implementation notes

- **Two-tower loss.** logits = (u·v)/τ − log p(j), where p(j) is the share of
  training positives that are item j (Yi et al., 2019). The correction is
  added after the temperature. In the demo, removing it cuts Recall@10 by about
  13×.
- **Item–item ranking.** `ItemItem.score_user(mode="predict")` is the
  normalised vote of the thesis (a predicted star rating). For top-N lists the
  default `mode="rank"` uses the un-normalised sum of sim·(r − user mean),
  because the normalised average lets a movie with one strong neighbour beat
  movies backed by many. The evaluation reports both.
- **Windows.** K-means runs inside `threadpool_limits(4)`. Without it, the
  OpenMP runtimes of PyTorch and scikit-learn can slow it down a lot.
- **Item–item memory.** The similarity matrix is built in blocks of 1,024 items,
  so the full 45k × 45k dense matrix is never held in memory.
