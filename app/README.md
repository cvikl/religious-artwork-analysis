# Interactive t-SNE explorer

FastAPI + Plotly app: per-family weighted t-SNE over all extracted features,
with live CLIP zero-shot attribute editing (edit prompts, the server encodes
them with CLIP and rescores the whole dataset).

## Run locally

Requires `data/` populated (images + feature parquets — see repo README).

```bash
uvicorn app.main:app --port 8000
```

First start fits the t-SNE (~a minute) and caches it in `data/.tsne_cache.npz`.

## Deploy as a Hugging Face Space (free)

1. Create a Space (type: **Docker**) at huggingface.co/new-space.
2. Push this repository to it, with `data/` populated via git-lfs
   (`git lfs track "data/images/**" "data/features/*.parquet"`).
3. The included `Dockerfile` does the rest; the Space serves on port 7860.

Note: the CLIP label editor writes `app/clip_labels.json` — on a public
deployment consider making the Space private or removing write endpoints.
