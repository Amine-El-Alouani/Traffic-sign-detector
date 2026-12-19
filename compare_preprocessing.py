
import cv2
import joblib
import kagglehub
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import accuracy_score

# Dataset and model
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

def get_features(img):

    if img is None:
        raise ValueError("Invalid image")

    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.resize(
        img,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    img = cv2.equalizeHist(img)

    return hog.compute(img).flatten()


def read_image(path):
    img = cv2.imread(str(data / path))

    if img is None:
        raise ValueError(f"Cannot read {path}")

    return img


test = pd.read_csv(data / "Test.csv")

X_full = []
X_roi = []

print("Comparing preprocessing methods...")

for _, row in test.iterrows():

    img = read_image(row["Path"])

    # Method A: full image
    X_full.append(get_features(img))

    # Method B: ROI
    x1 = int(row["Roi.X1"])
    y1 = int(row["Roi.Y1"])
    x2 = int(row["Roi.X2"])
    y2 = int(row["Roi.Y2"])

    roi = img[y1:y2, x1:x2]

    if roi.size == 0:
        raise ValueError(f"Invalid ROI: {row['Path']}")

    X_roi.append(get_features(roi))

X_full = np.asarray(X_full, dtype=np.float32)
X_roi = np.asarray(X_roi, dtype=np.float32)

y_test = test["ClassId"].to_numpy()

pred_full = model.predict(X_full)
pred_roi = model.predict(X_roi)

acc_full = accuracy_score(y_test, pred_full)
acc_roi = accuracy_score(y_test, pred_roi)

print("\n========== COMPARISON ==========")

print(f"Full image accuracy: {acc_full * 100:.2f}%")
print(f"ROI image accuracy:  {acc_roi * 100:.2f}%")

print("================================")
