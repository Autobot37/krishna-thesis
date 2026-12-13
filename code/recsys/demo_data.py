"""Generate a small synthetic dataset in the exact TheMoviesDataset CSV format.

The real dataset (Kaggle "rounakbanik/the-movies-dataset") is large. This
generator lets the whole pipeline run end to end in a minute. Movies belong to
hidden themes; users prefer a few themes, so the models have real structure to
learn (results on demo data are only a smoke test, not thesis results).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

THEMES = {
    "space":   (["Science Fiction", "Adventure"], ["space", "alien", "spaceship", "future", "planet"],
                "A crew travels across the galaxy and meets a strange alien civilisation on a distant planet."),
    "heist":   (["Crime", "Thriller"], ["heist", "robbery", "bank", "gang", "betrayal"],
                "A gang of thieves plans the perfect bank robbery, but betrayal turns the heist into chaos."),
    "romance": (["Romance", "Comedy"], ["love", "wedding", "friendship", "city", "dating"],
                "Two strangers in a big city fall in love despite a series of funny misunderstandings."),
    "war":     (["War", "Drama", "History"], ["soldier", "battle", "world war", "army", "survival"],
                "Young soldiers fight to survive a brutal battle during the world war."),
    "horror":  (["Horror"], ["ghost", "haunted house", "curse", "demon", "night"],
                "A family moves into a haunted house where a demon curse awakens every night."),
    "family":  (["Animation", "Family"], ["talking animals", "friendship", "magic", "journey", "kids"],
                "A group of talking animals goes on a magical journey to find their way home."),
    "docu":    (["Documentary", "Music"], ["music", "band", "concert", "biography", "interview"],
                "Interviews and concert footage tell the true story of a legendary rock band."),
    "detective": (["Mystery", "Crime"], ["detective", "murder", "investigation", "police", "secret"],
                "A tired detective investigates a murder and uncovers a secret the police tried to hide."),
}
ADJ = ["Dark", "Last", "Silent", "Golden", "Broken", "Hidden", "Final", "Lost", "Red", "Midnight",
       "Eternal", "Wild", "Secret", "Frozen", "Burning", "Little"]
NOUN = ["Horizon", "Promise", "Empire", "River", "Signal", "Kingdom", "Shadow", "Garden", "Storm",
        "Echo", "Voyage", "Code", "Heart", "Mirror", "Frontier", "Summer"]
OPENERS = ["In this film,", "Set in a small town,", "Based on a true story,", "In the near future,",
           "Years after a tragedy,", ""]


def generate(out_dir: str, n_movies: int = 1500, n_users: int = 3000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    theme_names = list(THEMES)

    movies, keywords, links = [], [], []
    movie_theme = np.empty(n_movies, dtype=int)
    for i in range(n_movies):
        t = rng.integers(len(theme_names))
        movie_theme[i] = t
        genres, kws, base = THEMES[theme_names[t]]
        tmdb_id = 10_000 + i
        kw = [str(w) for w in rng.choice(kws, size=3, replace=False)]
        title = f"The {rng.choice(ADJ)} {rng.choice(NOUN)}"
        if rng.random() < 0.3:
            title += f" {rng.integers(2, 4)}"
        movies.append({
            "adult": "False",
            "id": str(tmdb_id),
            "imdb_id": f"tt{1_000_000 + i}",
            "title": title,
            "overview": f"{rng.choice(OPENERS)} {base} Themes: {', '.join(kw)}.".strip(),
            "genres": str([{"id": 1 + theme_names.index(theme_names[t]) * 10 + j, "name": g}
                           for j, g in enumerate(genres)]),
            "release_date": f"{rng.integers(1970, 2017)}-{rng.integers(1, 13):02d}-15",
            "runtime": float(rng.integers(80, 160)),
            "vote_average": round(float(rng.uniform(4, 9)), 1),
            "vote_count": int(rng.integers(5, 5000)),
            "poster_path": "",
        })
        keywords.append({"id": tmdb_id,
                         "keywords": str([{"id": 100 + k, "name": w} for k, w in enumerate(kw)])})
        links.append({"movieId": i + 1, "imdbId": 1_000_000 + i, "tmdbId": float(tmdb_id)})

    # a few malformed rows, like the real file
    movies.append({**movies[0], "id": "1997-08-20", "title": "broken row"})
    movies.append(dict(movies[5]))  # duplicate id

    # popularity: Zipf-like long tail
    pop = rng.zipf(1.6, size=n_movies).astype(float)
    pop = np.minimum(pop, 200)
    ratings = []
    t0 = 1_000_000_000
    for u in range(n_users):
        likes = rng.choice(len(theme_names), size=rng.integers(1, 3), replace=False)
        n = int(rng.integers(8, 60))
        w = pop * np.where(np.isin(movie_theme, likes), 8.0, 1.0)
        items = rng.choice(n_movies, size=min(n, n_movies), replace=False, p=w / w.sum())
        times = np.sort(rng.integers(t0, t0 + 300_000_000, size=len(items)))
        for it, ts in zip(items, times):
            liked = movie_theme[it] in likes
            r = rng.normal(4.2 if liked else 2.6, 0.7)
            r = float(np.clip(np.round(r * 2) / 2, 0.5, 5.0))
            ratings.append((u + 1, it + 1, r, int(ts)))

    pd.DataFrame(movies).to_csv(os.path.join(out_dir, "movies_metadata.csv"), index=False)
    pd.DataFrame(keywords).to_csv(os.path.join(out_dir, "keywords.csv"), index=False)
    pd.DataFrame(links).to_csv(os.path.join(out_dir, "links.csv"), index=False)
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        os.path.join(out_dir, "ratings.csv"), index=False)
    with open(os.path.join(out_dir, "DEMO_DATA.json"), "w") as f:
        json.dump({"synthetic": True, "n_movies": n_movies, "n_users": n_users,
                   "n_ratings": len(ratings), "seed": seed}, f, indent=2)
    print(f"demo data: {n_movies} movies, {n_users} users, {len(ratings)} ratings -> {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw_demo")
    p.add_argument("--movies", type=int, default=1500)
    p.add_argument("--users", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    generate(a.out, a.movies, a.users, a.seed)
