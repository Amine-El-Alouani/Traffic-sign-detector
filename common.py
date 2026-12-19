"""Shared code: paths, dataset download, preprocessing, HOG features, inference.

Everything that must be identical between training, evaluation and the web app
lives here, so the three can never drift apart.

Pipeline (matches the cahier de charge):
  1. Preprocessing : crop the sign, resize to 32x32, contrast normalisation (CLAHE)
  2. Features      : HOG (+ a tiny optional colour descriptor)
  3. Learning      : linear SVM / RBF SVM / Random Forest (scikit-learn, CPU)
  4. Recognition   : class + confidence, with a "not sure" option
"""

import shutil
from pathlib import Path

import cv2
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "gtsrb"
MODEL_PATH = BASE_DIR / "model.joblib"
REPORTS_DIR = BASE_DIR / "reports"
KAGGLE_HANDLE = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"

SIZE = 32  # fixed thumbnail size required by the brief

NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80",
    "Speed limit 100", "Speed limit 120", "No passing",
    "No passing for trucks", "Right-of-way at next intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "Trucks prohibited",
    "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows on the right", "Road work", "Traffic signals",
    "Pedestrians", "Children crossing", "Bicycles crossing", "Ice or snow",
    "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left", "Roundabout",
    "End of no passing", "End of no passing for trucks",
]

# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------

def _find_root(folder: Path):
    """Return the folder that contains Train.csv and Test.csv (or None)."""
    if not folder.exists():
        return None
    for csv in folder.rglob("Train.csv"):
        if (csv.parent / "Test.csv").exists():
            return csv.parent
    return None


def ensure_data() -> Path:
    """Make sure GTSRB is inside ./data/gtsrb and return its root folder."""
    root = _find_root(DATA_DIR)
    if root is not None:
        return root

    import kagglehub

    print(f"Downloading GTSRB into {DATA_DIR} ...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        kagglehub.dataset_download(KAGGLE_HANDLE, output_dir=str(DATA_DIR))
    except TypeError:
        # older kagglehub without output_dir: download to cache, then copy
        cache = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
        shutil.copytree(cache, DATA_DIR, dirs_exist_ok=True)

    root = _find_root(DATA_DIR)
    if root is None:
        raise RuntimeError(f"Train.csv / Test.csv not found under {DATA_DIR}")
    return root


# ------------------------------------------------------------------
# Preprocessing + features
# ------------------------------------------------------------------

_hog = cv2.HOGDescriptor(
    (SIZE, SIZE),  # winSize
    (8, 8),        # blockSize  (2x2 cells)
    (4, 4),        # blockStride
    (4, 4),        # cellSize   -> finer than before, keeps speed-limit digits
    9,             # nbins
)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def to_bgr(img):
    """Any decoded image (gray / BGR / BGRA) -> uint8 BGR."""
    if img is None:
        raise ValueError("Invalid image")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        return (bgr * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    if img.shape[2] == 3:
        return img
    raise ValueError("Unsupported image format")


def crop_roi(img, roi):
    """Crop (x1, y1, x2, y2), clamped to the image."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = roi
    x1, x2 = max(0, min(int(x1), w - 1)), max(1, min(int(x2), w))
    y1, y2 = max(0, min(int(y1), h - 1)), max(1, min(int(y2), h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Empty ROI")
    return img[y1:y2, x1:x2]


def _color_feature(bgr32):
    """Saturation-weighted hue histogram on a 2x2 grid (32 values).

    Cheap extra cue: red (prohibition/danger) vs blue (mandatory) signs.
    """
    hsv = cv2.cvtColor(bgr32, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    half = SIZE // 2
    out = []
    for ys in (slice(0, half), slice(half, SIZE)):
        for xs in (slice(0, half), slice(half, SIZE)):
            hist, _ = np.histogram(hue[ys, xs], bins=8, range=(0, 180),
                                   weights=sat[ys, xs])
            out.append(hist / (half * half))
    return np.concatenate(out).astype(np.float32)


def extract_features(bgr, use_color=True):
    """Cropped BGR sign -> feature vector."""
    small = cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)                      # contrast normalisation
    feat = _hog.compute(gray).ravel().astype(np.float32)
    if use_color:
        feat = np.concatenate([feat, _color_feature(small)])
    return feat


# ------------------------------------------------------------------
# Inference
# ------------------------------------------------------------------

def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def get_scores(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)


def get_probs(artifact, X):
    """Calibrated class probabilities (temperature scaling for SVMs)."""
    scores = get_scores(artifact["model"], X)
    T = artifact.get("temperature")
    return _softmax(scores * T) if T is not None else scores


def load_artifact(path=MODEL_PATH):
    return joblib.load(path)


def predict_topk(artifact, bgr, k=3):
    """Return [(class_id, name, probability), ...] sorted best first."""
    feat = extract_features(bgr, artifact["use_color"])[None, :]
    probs = get_probs(artifact, feat)[0]
    classes = artifact["classes"]
    order = np.argsort(-probs)[:k]
    return [(int(classes[i]), NAMES[int(classes[i])], float(probs[i]))
            for i in order]