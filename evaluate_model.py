
import cv2
import joblib
import kagglehub
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET AND MODEL
# ==========================================

data = Path(
    kagglehub.dataset_download(
        "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
    )
)

artifact = joblib.load("model.joblib")
model = artifact["model"]

hog = cv2.HOGDescriptor(
    (32, 32),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)

# ==========================================
# 2. PREPROCESSING
# ==========================================

def extract_features(row):

    img = cv2.imread(
        str(data / row["Path"]),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise ValueError(f"Cannot read {row['Path']}")

    # Extract the sign using ROI coordinates
    x1 = int(row["Roi.X1"])
    y1 = int(row["Roi.Y1"])
    x2 = int(row["Roi.X2"])
    y2 = int(row["Roi.Y2"])

    # Keep coordinates inside the image
    h, w = img.shape

    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h))

    img = img[y1:y2, x1:x2]

    if img.size == 0:
        raise ValueError(f"Empty ROI: {row['Path']}")

    img = cv2.resize(
        img,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    img = cv2.equalizeHist(img)

    return hog.compute(img).flatten()


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

print("Loading test dataset...")

test = pd.read_csv(data / "Test.csv")

X_test = np.asarray(
    [
        extract_features(row)
        for _, row in test.iterrows()
    ],
    dtype=np.float32
)

y_test = test["ClassId"].to_numpy()

# ==========================================
# 4. PREDICTION
# ==========================================

print("Predicting...")

pred = model.predict(X_test)

# ==========================================
# 5. EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, pred)

print("\n================================")
print("FINAL TEST ACCURACY")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        pred,
        zero_division=0
    )
)

# ==========================================
# 6. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    pred,
    labels=range(43)
)

np.save("confusion_matrix.npy", cm)

# ==========================================
# 7. MOST CONFUSED CLASSES
# ==========================================

errors = pd.DataFrame({
    "Actual": y_test,
    "Predicted": pred
})

errors = errors[
    errors["Actual"] != errors["Predicted"]
]

print("\nMost frequent classification errors:")

print(
    errors.groupby(
        ["Actual", "Predicted"]
    )
    .size()
    .sort_values(ascending=False)
    .head(20)
)

print("\nEvaluation completed!")
