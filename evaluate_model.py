"""Evaluate on the official GTSRB test set.

    python evaluate_model.py            # ROI-cropped signs (normal case)
    python evaluate_model.py --no-roi   # full images, to see how much cropping matters
"""

import argparse

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from common import (NAMES, REPORTS_DIR, crop_roi, ensure_data,
                    extract_features, get_probs, load_artifact)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-roi", action="store_true")
    args = ap.parse_args()

    art = load_artifact()
    root = ensure_data()
    test = pd.read_csv(root / "Test.csv")

    feats = []
    for path, x1, y1, x2, y2 in test[["Path", "Roi.X1", "Roi.Y1",
                                      "Roi.X2", "Roi.Y2"]].itertuples(index=False):
        img = cv2.imread(str(root / path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read {path}")
        if not args.no_roi:
            img = crop_roi(img, (x1, y1, x2, y2))
        feats.append(extract_features(img, art["use_color"]))
    X = np.asarray(feats, dtype=np.float32)
    y = test["ClassId"].to_numpy()

    probs = get_probs(art, X)
    classes = np.asarray(art["classes"])
    pred = classes[probs.argmax(1)]
    conf = probs.max(1)

    acc = (pred == y).mean()
    print(f"\nTest accuracy ({'full image' if args.no_roi else 'ROI crop'}, "
          f"{art['model_type']}): {acc:.2%}\n")

    print("Accuracy vs. rejection threshold (reject = 'not sure'):")
    for t in (0.0, 0.3, 0.5, 0.7, 0.9):
        keep = conf >= t
        print(f"  conf >= {t:.1f}: answers {keep.mean():6.1%} of images, "
              f"accuracy on those {(pred[keep] == y[keep]).mean():.2%}")

    print("\nPer-class report:")
    print(classification_report(y, pred, labels=range(43),
                                target_names=NAMES, zero_division=0))

    err = pd.DataFrame({"true": y, "pred": pred})
    err = err[err.true != err.pred]
    top = err.groupby(["true", "pred"]).size().sort_values(ascending=False).head(15)
    print("Most frequent confusions:")
    for (t, p), n in top.items():
        print(f"  {n:4d}  {NAMES[t]}  ->  {NAMES[p]}")

    REPORTS_DIR.mkdir(exist_ok=True)
    cm = confusion_matrix(y, pred, labels=range(43))
    np.save(REPORTS_DIR / "confusion_matrix.npy", cm)
    cmn = cm / cm.sum(1, keepdims=True).clip(1)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Normalised confusion matrix - accuracy {acc:.2%}")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=130)
    print("\nSaved reports/confusion_matrix.png and .npy")


if __name__ == "__main__":
    main()