
import cv2
import joblib
import numpy as np

from pathlib import Path
from flask import Flask, render_template, request

app = Flask(__name__)

# Charger le modèle entraîné
BASE_DIR = Path(__file__).resolve().parent
artifact = joblib.load(BASE_DIR / "model.joblib")

model = artifact["model"]

# Configuration HOG identique à l'entraînement
hog = cv2.HOGDescriptor(
    (32, 32),
    (16, 16),
    (8, 8),
    (8, 8),
    9
)

# Noms des 43 classes GTSRB
NAMES = [
    "Speed limit 20",
    "Speed limit 30",
    "Speed limit 50",
    "Speed limit 60",
    "Speed limit 70",
    "Speed limit 80",
    "End of speed limit 80",
    "Speed limit 100",
    "Speed limit 120",
    "No passing",
    "No passing for trucks",
    "Right-of-way at next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Trucks prohibited",
    "No entry",
    "General caution",
    "Dangerous curve left",
    "Dangerous curve right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Ice or snow",
    "Wild animals crossing",
    "End of all limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout",
    "End of no passing",
    "End of no passing for trucks"
]


def preprocess(img):
    """Prétraitement identique à compare_preprocessing.py."""

    if img is None:
        raise ValueError("Image invalide.")

    # Conversion en niveaux de gris
    if len(img.shape) == 2:
        gray = img

    elif len(img.shape) == 3 and img.shape[2] == 4:
        # Gérer les images avec transparence
        alpha = img[:, :, 3] / 255.0
        bgr = img[:, :, :3]

        background = np.ones_like(bgr) * 255
        img = (
            bgr * alpha[:, :, None]
            + background * (1 - alpha[:, :, None])
        ).astype(np.uint8)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    elif len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    else:
        raise ValueError("Format d'image non supporté.")

    # Redimensionnement
    resized = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    # Égalisation de l'histogramme
    equalized = cv2.equalizeHist(resized)

    return equalized


def recognize(img):
    # Image complète, sans ROI
    processed = preprocess(img)

    # Extraction HOG
    features = hog.compute(processed).flatten()

    # Prédiction
    prediction = int(model.predict([features])[0])

    return NAMES[prediction]


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    error = None

    if request.method == "POST":

        file = request.files.get("image")

        if file and file.filename:

            try:
                image_bytes = file.read()

                img = cv2.imdecode(
                    np.frombuffer(image_bytes, np.uint8),
                    cv2.IMREAD_UNCHANGED
                )

                prediction = recognize(img)

            except Exception as e:
                error = f"Erreur : {str(e)}"

        else:
            error = "Veuillez sélectionner une image."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=8080,
        debug=False
    )
