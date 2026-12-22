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

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def _hog_feature(gray):
    """Small, dependency-free HOG implementation for OpenCV 4 and 5."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(gx, gy)
    angle = (cv2.phase(gx, gy, angleInDegrees=True) % 180.0)

    cell = 8
    bins = 9
    width = (SIZE // cell) * cell
    height = (SIZE // cell) * cell
    hist = np.zeros((height // cell, width // cell, bins), dtype=np.float32)

    for y in range(height // cell):
        for x in range(width // cell):
            mag = magnitude[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell]
            ang = angle[y * cell:(y + 1) * cell, x * cell:(x + 1) * cell]
            for yy in range(cell):
                for xx in range(cell):
                    a = float(ang[yy, xx]) % 180.0
                    pos = a / (180.0 / bins)
                    lo = int(np.floor(pos)) % bins
                    hi = (lo + 1) % bins
                    frac = pos - np.floor(pos)
                    hist[y, x, lo] += mag[yy, xx] * (1.0 - frac)
                    hist[y, x, hi] += mag[yy, xx] * frac

    out = []
    block = 2
    for y in range(hist.shape[0] - block + 1):
        for x in range(hist.shape[1] - block + 1):
            block_h = hist[y:y + block, x:x + block].ravel().astype(np.float32)
            norm = np.sqrt(np.dot(block_h, block_h) + 1e-6)
            out.append(block_h / norm)
    return np.concatenate(out).astype(np.float32)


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


def detect_sign_regions(bgr):
    """Propose sign-like regions using colour and contour geometry.

    This experimental detector is intentionally separate from the classifier:
    it returns candidate boxes, which can then be classified by the existing model.
    """
    height, width = bgr.shape[:2]
    scale = min(1.0, 1280.0 / max(height, width))
    if scale < 1.0:
        work = cv2.resize(
            bgr, (round(width * scale), round(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = bgr

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array((0, 65, 45)), np.array((12, 255, 255))),
        cv2.inRange(hsv, np.array((165, 65, 45)), np.array((180, 255, 255))),
    )
    blue = cv2.inRange(hsv, np.array((90, 55, 40)), np.array((135, 255, 255)))
    yellow = cv2.inRange(hsv, np.array((15, 65, 65)), np.array((38, 255, 255)))
    mask = cv2.bitwise_or(cv2.bitwise_or(red, blue), yellow)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    work_h, work_w = work.shape[:2]
    image_area = work_h * work_w
    min_area = max(90, image_area * 0.00012)
    candidates = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 18 or max(w, h) > min(work_w, work_h) * 0.6:
            continue
        ratio = w / float(h)
        if not 0.55 <= ratio <= 1.65:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if not 3 <= len(polygon) <= 16 or not cv2.isContourConvex(polygon):
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0 or area / hull_area < 0.6:
            continue

        candidates.append((
            area / image_area,
            (round(x / scale), round(y / scale),
             round((x + w) / scale), round((y + h) / scale)),
        ))

    candidates.sort(key=lambda item: item[0], reverse=True)
    kept = []
    for score, box in candidates:
        x1, y1, x2, y2 = box
        box_area = (x2 - x1) * (y2 - y1)
        duplicate = False
        for _, other in kept:
            ox1, oy1, ox2, oy2 = other
            intersection = max(0, min(x2, ox2) - max(x1, ox1)) * max(
                0, min(y2, oy2) - max(y1, oy1)
            )
            union = box_area + (ox2 - ox1) * (oy2 - oy1) - intersection
            if union > 0 and intersection / union > 0.35:
                duplicate = True
                break
        if not duplicate:
            kept.append((score, box))
        if len(kept) == 20:
            break
    return sorted((box for _, box in kept), key=lambda box: (box[1], box[0]))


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
    feat = _hog_feature(gray)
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
    artifact = joblib.load(path)
    # Support the original LinearSVC model committed with the project.
    artifact.setdefault("use_color", False)
    artifact.setdefault("temperature", None)
    artifact.setdefault("size", SIZE)
    artifact.setdefault("model_type", "legacy-linear-svm")
    return artifact


def predict_topk(artifact, bgr, k=3):
    """Return [(class_id, name, probability), ...] sorted best first."""
    feat = extract_features(bgr, artifact["use_color"])[None, :]
    probs = get_probs(artifact, feat)[0]
    classes = artifact["classes"]
    order = np.argsort(-probs)[:k]
    return [(int(classes[i]), NAMES[int(classes[i])], float(probs[i]))
            for i in order]