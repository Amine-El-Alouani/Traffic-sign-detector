"""Train the HOG + (SVM | Random Forest) classifier.

Usage:
    python train_model.py                 # fast linear SVM
    python train_model.py --model rbf     # slower, usually the most accurate
    python train_model.py --model rf      # Random Forest
    python train_model.py --aug 3 --no-color
"""

import argparse
import time

import cv2
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC

from common import (MODEL_PATH, SIZE, crop_roi, ensure_data,
                    extract_features, get_scores, _softmax)


# ------------------------------------------------------------------
# Augmentation (training only): makes the model robust to the loose /
# off-centre crops a user will draw in the web app, and to bad lighting.
# ------------------------------------------------------------------

def augment_crop(img, roi, rng):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = roi
    bw, bh = x2 - x1, y2 - y1

    margin = rng.uniform(0.0, 0.25)                    # looser crop
    dx, dy = rng.uniform(-0.1, 0.1, 2)                 # off-centre
    nx1 = x1 - margin * bw + dx * bw
    nx2 = x2 + margin * bw + dx * bw
    ny1 = y1 - margin * bh + dy * bh
    ny2 = y2 + margin * bh + dy * bh
    crop = crop_roi(img, (nx1, ny1, nx2, ny2))

    ch, cw = crop.shape[:2]
    M = cv2.getRotationMatrix2D((cw / 2, ch / 2),
                                rng.uniform(-12, 12), rng.uniform(0.9, 1.1))
    crop = cv2.warpAffine(crop, M, (cw, ch), borderMode=cv2.BORDER_REPLICATE)

    crop = cv2.convertScaleAbs(crop, alpha=rng.uniform(0.6, 1.4),
                               beta=rng.uniform(-40, 40))
    if rng.random() < 0.3:
        crop = cv2.GaussianBlur(crop, (3, 3), 0)
    return crop


def process_row(path, roi, n_aug, seed, use_color):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return []
    out = [(extract_features(crop_roi(img, roi), use_color), False)]
    rng = np.random.default_rng(seed)
    for _ in range(n_aug):
        try:
            out.append((extract_features(augment_crop(img, roi, rng),
                                         use_color), True))
        except ValueError:
            pass
    return out


# ------------------------------------------------------------------

def build_model(kind, C, alpha):
    if kind == "linear":
        # linear SVM (hinge loss) trained with SGD: scales to ~100k samples on
        # CPU, whereas LinearSVC/liblinear takes far too long on 43 classes
        clf = SGDClassifier(loss="hinge", alpha=alpha, max_iter=40, tol=None,
                            class_weight="balanced", n_jobs=-1, random_state=42)
        return make_pipeline(StandardScaler(), clf)
    if kind == "rbf":
        clf = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced",
                  decision_function_shape="ovr")
        return make_pipeline(StandardScaler(), clf)
    if kind == "rf":
        return RandomForestClassifier(n_estimators=400, n_jobs=-1,
                                      class_weight="balanced_subsample",
                                      random_state=42)
    raise ValueError(kind)


def fit_temperature(scores, y_idx):
    """Pick T minimising log-loss of softmax(scores * T) on validation."""
    best_T, best_nll = 1.0, np.inf
    for T in np.logspace(-2, 2, 80):
        p = _softmax(scores * T)
        nll = -np.log(p[np.arange(len(y_idx)), y_idx] + 1e-12).mean()
        if nll < best_nll:
            best_T, best_nll = T, nll
    return float(best_T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["linear", "rbf", "rf"], default="linear")
    ap.add_argument("--C", type=float, default=10.0, help="RBF SVM C")
    ap.add_argument("--alpha", type=float, default=1e-5,
                    help="linear SVM regularisation (smaller = less regularised)")
    ap.add_argument("--aug", type=int, default=1,
                    help="augmented copies per training image")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()

    use_color = not args.no_color

    root = ensure_data()
    df = pd.read_csv(root / "Train.csv")
    print(f"{len(df)} training images, {df.ClassId.nunique()} classes")

    # track id = class_track from the file name (00020_00007_00012.png);
    # all frames of one physical sign must stay on the same side of the split
    stem = df["Path"].str.split("/").str[-1].str.rsplit(".", n=1).str[0]
    groups = stem.str.split("_").str[:2].str.join("_").to_numpy()

    print("Extracting features ...")
    t0 = time.time()
    paths = [str(root / p) for p in df["Path"]]
    rois = df[["Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]].to_numpy()
    results = Parallel(n_jobs=args.jobs, batch_size=64, verbose=2)(
        delayed(process_row)(paths[i], rois[i], args.aug, 1000 + i, use_color)
        for i in range(len(df))
    )
    print(f"  done in {time.time() - t0:.0f}s")

    X, y, g, is_aug = [], [], [], []
    for i, rows in enumerate(results):
        for feat, aug in rows:
            X.append(feat)
            y.append(df.ClassId.iloc[i])
            g.append(groups[i])
            is_aug.append(aug)
    X = np.asarray(X, dtype=np.float32)
    y, g, is_aug = np.asarray(y), np.asarray(g), np.asarray(is_aug)
    print("Features:", X.shape)

    # split by track, never by image
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr, va = next(gss.split(X, y, g))
    va = va[~is_aug[va]]            # validate on clean crops only
    print(f"train {len(tr)}  val {len(va)} (track-disjoint)")

    print(f"Training {args.model} ...")
    t0 = time.time()
    model = build_model(args.model, args.C, args.alpha)
    model.fit(X[tr], y[tr])
    print(f"  done in {time.time() - t0:.0f}s")

    pred = model.predict(X[va])
    print(f"Validation accuracy (track-disjoint): {accuracy_score(y[va], pred):.2%}")

    classes = model.classes_
    temperature = None
    if args.model != "rf":
        y_idx = np.searchsorted(classes, y[va])
        temperature = fit_temperature(get_scores(model, X[va]), y_idx)
        print(f"Calibration temperature: {temperature:.2f}")

    joblib.dump({
        "model": model,
        "classes": classes,
        "use_color": use_color,
        "temperature": temperature,
        "size": SIZE,
        "model_type": args.model,
    }, MODEL_PATH, compress=3)
    print("Saved", MODEL_PATH)


if __name__ == "__main__":
    main()