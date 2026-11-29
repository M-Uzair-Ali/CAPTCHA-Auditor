"""Run the full step-2 pipeline over labels.csv.

python -m src.build_features
Outputs (data/features/):
  char_features.npz  X, y, img_id, pos, level, natural
  image_features.csv one row per image incl. train/val/test split
"""
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C
from .features import char_features, image_features
from .preprocess import preprocess
from .segment import segment

OUT = C.DATA_DIR / "features"


def _work(args):
    idx, fname, text = args
    gray = cv2.imread(str(C.GEN_DIR / fname), cv2.IMREAD_GRAYSCALE)
    bw, clean = preprocess(gray)
    masks, natural = segment(clean, len(text))
    X = np.stack([char_features(m) for m in masks])
    return idx, X, image_features(gray, bw, clean, masks, natural), len(masks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.GEN_DIR / "labels.csv")
    jobs = list(zip(df.index, df.filename, df.text))
    with Pool(os.cpu_count()) as pool:
        results = pool.map(_work, jobs, chunksize=50)

    # split by IMAGE (stratified by level) so characters of one CAPTCHA never
    # appear in both train and test
    idx = df.index.values
    tr, rest = train_test_split(idx, test_size=0.30, stratify=df.level, random_state=C.SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=df.level[rest], random_state=C.SEED)
    df["split"] = "train"
    df.loc[va, "split"] = "val"
    df.loc[te, "split"] = "test"

    Xs, ys, img_ids, poss, levels, nats, rows = [], [], [], [], [], [], []
    for idx_, X, feats, n in results:
        text, lv = df.at[idx_, "text"], df.at[idx_, "level"]
        for p in range(len(X)):
            if p < len(text):
                Xs.append(X[p]); ys.append(text[p]); img_ids.append(idx_)
                poss.append(p); levels.append(lv); nats.append(feats["natural_segmentation"])
        rows.append(dict(idx=idx_, **feats))
    np.savez_compressed(OUT / "char_features.npz", X=np.stack(Xs), y=np.array(ys),
                        img_id=np.array(img_ids), pos=np.array(poss),
                        level=np.array(levels), natural=np.array(nats))
    out = df.join(pd.DataFrame(rows).set_index("idx"))
    out.to_csv(OUT / "image_features.csv", index=False)

    print("char matrix:", np.stack(Xs).shape)
    print("\nNatural segmentation rate by level (CC count == length):")
    print(out.groupby("level").natural_segmentation.mean().round(3).to_string())
    print("\nMean overlap ratio / noise ratio by level:")
    print(out.groupby("level")[["overlap_ratio", "noise_pixel_ratio"]].mean().round(3))


if __name__ == "__main__":
    main()
