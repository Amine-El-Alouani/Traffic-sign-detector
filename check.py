import cv2, joblib, kagglehub
import pandas as pd
from pathlib import Path

data = Path(kagglehub.dataset_download("meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"))
model = joblib.load("model.joblib")
hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)

def features(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    img = cv2.equalizeHist(cv2.resize(img, (32, 32)))
    return hog.compute(img).ravel()

test = pd.read_csv(data / "Test.csv").sample(500, random_state=0)
pred = model.predict([features(data / p) for p in test["Path"]])
print(f"all signs: {(pred == test.ClassId).mean():.1%}")

is100 = (test.ClassId == 7).to_numpy()
print("real 'Speed limit 100' photos were predicted as:")
print(pd.Series(pred[is100]).value_counts().to_string())