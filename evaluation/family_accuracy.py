"""
Religion-classification accuracy per feature family, under two protocols:

  pooled — stratified 5-fold CV: "is there any association at all?"
  LOSO   — leave-one-source-out: "does it transfer to an unseen museum?"

The gap between the two columns measures source leakage: features that
encode museum reproduction style (scan texture, framing) score high pooled
but collapse under LOSO.

Requires all feature parquets in data/features/ (run the extractors first).
Usage: python evaluation/family_accuracy.py
"""

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SELECTED = "data/artwork_metadata.csv"
FEAT = "data/features"


def aligned(order, path, veccol=None, cols_=None):
    df = pd.read_parquet(path).drop_duplicates("filename")
    m = order[["filename"]].merge(df, on="filename", how="left")
    if veccol is not None:
        dim = len(next(v for v in m[veccol] if v is not None and not isinstance(v, float)))
        return np.stack([np.asarray(v, float)
                         if v is not None and not isinstance(v, float)
                         else np.zeros(dim) for v in m[veccol]])
    return m[cols_].fillna(0).to_numpy(float)


def main():
    gold = pd.read_csv(SELECTED, dtype=str).drop_duplicates("filename")
    hc = gold.merge(pd.read_parquet(f"{FEAT}/handcrafted.parquet"), on="filename")

    def cols(*prefs):
        return [c for c in hc.columns if c.startswith(prefs)]

    FAM = {
        "hc color": hc[cols("hc_hist_", "hc_norm_hist_", "hc_h_hist_", "hc_s_hist_",
                            "hc_v_hist_") + ["hc_avg_hue", "hc_avg_sat"]].to_numpy(),
        "hc light": hc[["hc_brightness", "hc_contrast", "hc_darkness",
                        "hc_edge_density"]].to_numpy(),
        "hc symmetry": hc[["hc_sym_lr", "hc_sym_tb"]].to_numpy(),
        "hc flatness": hc[cols("hc_flatness_")].to_numpy(),
        "hc texture": hc[cols("hc_fft_band_", "hc_lbp_")].to_numpy(),
        "hc lines": hc[cols("hc_hough_", "hc_angle_hist_") + ["hc_straight_ratio"]].to_numpy(),
    }
    FAM["hc ALL"] = np.hstack(list(FAM.values()))
    FAM["clip vector"] = aligned(hc, f"{FEAT}/clip.parquet", "clip_vector")
    FAM["clip scores"] = aligned(hc, f"{FEAT}/clip.parquet", "clip_scores")
    FAM["dino"] = aligned(hc, f"{FEAT}/dino.parquet", "dino_vector")
    FAM["faces"] = aligned(hc, f"{FEAT}/faces.parquet", "face_vector")
    FAM["pose"] = aligned(hc, f"{FEAT}/pose.parquet",
                          cols_=[f"main_skel_{i}" for i in range(34)]
                          + ["main_area", "n_persons"])

    y, src = hc["religion"].to_numpy(), hc["source"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    logo = LeaveOneGroupOut()

    def model(dim):
        if dim > 100:
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        return RandomForestClassifier(300, random_state=0, n_jobs=-1)

    print(f"{'family':14s} {'dims':>5s} {'pooled':>7s} {'LOSO':>6s}   (chance 0.250)")
    for name, X in FAM.items():
        pooled = cross_val_score(model(X.shape[1]), X, y, cv=cv).mean()
        parts = []
        for tr, te in logo.split(X, y, src):
            mdl = model(X.shape[1])
            mdl.fit(X[tr], y[tr])
            parts.append((len(te), mdl.score(X[te], y[te])))
        loso = sum(n * s for n, s in parts) / sum(n for n, s in parts)
        print(f"{name:14s} {X.shape[1]:5d} {pooled:7.3f} {loso:6.3f}")


if __name__ == "__main__":
    main()
