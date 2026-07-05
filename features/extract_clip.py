"""
CLIP (ViT-B/16) features for every image in data/artwork_metadata.csv.

Two outputs per image:
  clip_vector — 512-dim L2-normalised image embedding
  clip_scores — 27 cosine similarities against religious visual attributes

Output: data/features/clip.parquet   (checkpointed, resumable)
Usage:  python features/extract_clip.py [--batch-size 64]
"""

import argparse
from pathlib import Path

import clip
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

IMAGES = Path("data/images")
SELECTED = Path("data/artwork_metadata.csv")
OUTPUT = Path("data/features/clip.parquet")

ATTRIBUTES = [
    # Christianity
    "a golden halo around a figure", "a crucifix or cross", "the virgin mary",
    "angels with wings", "a nativity scene", "biblical figures in robes",
    # Islam
    "arabic calligraphy", "geometric arabesque patterns", "a mosque with a minaret",
    "an illuminated quran manuscript", "islamic tile patterns",
    # Buddhism
    "a buddha statue", "a lotus flower", "a thangka painting", "a mandala",
    "a dharma wheel", "a bodhisattva figure",
    # Hinduism
    "a deity with multiple arms", "ganesha the elephant god", "a colorful hindu temple",
    "krishna playing the flute", "dancing shiva nataraja",
    # Cross-religion / general
    "gold leaf background", "religious figures in prayer", "sacred geometry",
    "incense and ritual objects", "a religious manuscript",
]

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=10, help="batches between checkpoints")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(SELECTED, dtype=str).drop_duplicates("filename")
    existing = pd.read_parquet(OUTPUT) if OUTPUT.exists() else pd.DataFrame(columns=["filename"])
    done = set(existing["filename"])
    todo = [f for f in sel["filename"] if f not in done]
    print(f"total={len(sel)}  done={len(done)}  todo={len(todo)}")

    model, preprocess = clip.load("ViT-B/16", device=args.device)
    model.eval()
    with torch.no_grad():
        tokens = clip.tokenize(ATTRIBUTES).to(args.device)
        text = model.encode_text(tokens).float()
        text = text / text.norm(dim=-1, keepdim=True)

    rows = existing.to_dict("records")
    batch, names = [], []

    def flush():
        nonlocal batch, names
        if not batch:
            return
        with torch.no_grad():
            imgs = torch.stack(batch).to(args.device)
            feats = model.encode_image(imgs).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            scores = (feats @ text.T).cpu().numpy()
            vecs = feats.cpu().numpy()
        for fn, v, s in zip(names, vecs, scores):
            rows.append({"filename": fn, "clip_vector": v.tolist(), "clip_scores": s.tolist()})
        batch, names = [], []

    for i, fn in enumerate(tqdm(todo)):
        try:
            batch.append(preprocess(Image.open(IMAGES / fn).convert("RGB")))
            names.append(fn)
        except Exception as e:
            print(f"FAIL {fn}: {e}")
        if len(batch) >= args.batch_size:
            flush()
            if (i // args.batch_size) % args.save_every == 0:
                pd.DataFrame(rows).to_parquet(OUTPUT, index=False)
    flush()
    pd.DataFrame(rows).to_parquet(OUTPUT, index=False)
    print(f"Wrote {OUTPUT}: {len(rows)} rows")


if __name__ == "__main__":
    main()
