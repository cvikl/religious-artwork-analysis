"""
DINOv2 (dinov2_vitb14) CLS-token features for every image in data/artwork_metadata.csv.

Output: data/features/dino.parquet   (checkpointed, resumable)
  filename, dino_vector (768 float32)

Usage:  python features/extract_dino.py [--batch-size 32]
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

IMAGES = Path("data/images")
SELECTED = Path("data/artwork_metadata.csv")
OUTPUT = Path("data/features/dino.parquet")

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

Image.MAX_IMAGE_PIXELS = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(SELECTED, dtype=str).drop_duplicates("filename")
    existing = pd.read_parquet(OUTPUT) if OUTPUT.exists() else pd.DataFrame(columns=["filename"])
    done = set(existing["filename"])
    todo = [f for f in sel["filename"] if f not in done]
    print(f"total={len(sel)}  done={len(done)}  todo={len(todo)}")

    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", verbose=False)
    model.eval().to(args.device)

    rows = existing.to_dict("records")
    batch, names = [], []

    def flush():
        nonlocal batch, names
        if not batch:
            return
        with torch.no_grad():
            feats = model(torch.stack(batch).to(args.device)).cpu().float().numpy()
        for fn, v in zip(names, feats):
            rows.append({"filename": fn, "dino_vector": v.tolist()})
        batch, names = [], []

    for i, fn in enumerate(tqdm(todo)):
        try:
            batch.append(TRANSFORM(Image.open(IMAGES / fn).convert("RGB")))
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
