
import cv2
import joblib
import kagglehub
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. DOWNLOAD DATASET
# ==========================================

print("Downloading GTSRB dataset...")

data = Path(
    kagglehub.dataset_download(
        "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
    )
)

# ==========================================
# 2. HOG DESCRIPTOR
# ==========================================

hog = cv2.HOGDescriptor(
    (32, 32),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)

# ==========================================
# 3. PREPROCESSING
# ==========================================

def preprocess(img):

    if img is None:
        raise ValueError("Invalid image")

    if img.ndim == 3:
        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

    img = cv2.resize(
        img,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    img = cv2.equalizeHist(img)

    return img


def extract_features(path):

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)

    img = preprocess(img)

    features = hog.compute(img).flatten()

    return features


# ==========================================
# 4. LOAD TRAINING IMAGES
# ==========================================

print("Loading training images...")

files = list((data / "Train").glob("*/*.png"))

X = []
y = []

for i, file in enumerate(files):

    try:
        X.append(extract_features(file))
        y.append(int(file.parent.name))

    except Exception as e:
        print("Error:", file, e)

    if (i + 1) % 5000 == 0:
        print(f"Processed {i + 1}/{len(files)}")

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

print("Features:", X.shape)
print("Classes:", len(np.unique(y)))

# ==========================================
# 5. TRAIN / VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 6. TRAIN SVM
# ==========================================

print("Training Linear SVM...")

model = LinearSVC(
    C=1.0,
    class_weight="balanced",
    max_iter=20000,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================================
# 7. VALIDATION
# ==========================================

pred = model.predict(X_val)

accuracy = accuracy_score(y_val, pred)

print("\nValidation Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        pred,
        zero_division=0
    )
)

# ==========================================
# 8. SAVE MODEL AND CONFIGURATION
# ==========================================

artifact = {
    "model": model,
    "hog": {
        "winSize": (32, 32),
        "blockSize": (16, 16),
        "blockStride": (8, 8),
        "cellSize": (8, 8),
        "nbins": 9
    },
    "image_size": (32, 32),
    "classes": list(range(43))
}

joblib.dump(artifact, "model.joblib")

print("\nModel saved successfully!")
