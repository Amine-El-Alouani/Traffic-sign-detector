import cv2
import numpy as np
from flask import Flask, render_template, request

from common import load_artifact, predict_topk, to_bgr

app = Flask(__name__)
artifact = load_artifact()

MIN_CONF = 0.5  # below this the app says "not sure" instead of guessing


@app.route("/", methods=["GET", "POST"])
def index():
    results, error, unsure = None, None, False

    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename:
            try:
                img = cv2.imdecode(np.frombuffer(file.read(), np.uint8),
                                   cv2.IMREAD_UNCHANGED)
                results = predict_topk(artifact, to_bgr(img), k=3)
                unsure = results[0][2] < MIN_CONF
            except Exception as e:
                error = str(e)
        else:
            error = "Please select an image."

    return render_template("index.html", results=results, unsure=unsure,
                           error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)