# A Multi-Strategy Movie Recommendation System

Dual Degree (B.Tech. + M.Tech.) thesis, Department of Mathematics and Computing
Technology, NIT Patna. Krishna Kumar (2253001), advisor Dr. Ayaz Ahmad.

- `NITP_Thesis/` — LaTeX thesis (NITP template). Output: `NITP_Thesis/main.pdf`
- `Beamer_Slides/` — Beamer presentation. Output: `Beamer_Slides/presentation.pdf`
- `code/` — implementation: data pipeline, the four strategies, experiments,
  FastAPI server, web demo and Modal deployment. See [code/README.md](code/README.md).

## Build

Thesis (run inside `NITP_Thesis/`):

```
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Slides (run inside `Beamer_Slides/`, twice):

```
pdflatex presentation.tex
pdflatex presentation.tex
```
