import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from common import load_artifact, predict_topk, to_bgr

app = Flask(__name__)
artifact = load_artifact()

MIN_CONF = 0.5  # below this the app says "not sure" instead of guessing
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def decode_upload(file):
    if not file or not file.filename:
        raise ValueError("Please select an image.")
    data = file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Image is too large. Maximum size is 10 MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unsupported or corrupted image.")
    h, w = img.shape[:2]
    if h < 32 or w < 32:
        raise ValueError("Image is too small. Upload an image at least 32 x 32 pixels.")
    return img


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": artifact.get("model_type", "legacy-linear-svm")})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        img = decode_upload(request.files.get("image"))
        results = predict_topk(artifact, to_bgr(img), k=3)
        top = results[0]
        return jsonify({
            "prediction": {"classId": top[0], "name": top[1], "confidence": top[2]},
            "topK": [{"classId": cid, "name": name, "confidence": prob}
                      for cid, name, prob in results],
            "unsure": top[2] < MIN_CONF,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "The image could not be analysed."}), 500


@app.route("/", methods=["GET", "POST"])
def index():
    results, error, unsure = None, None, False
    if request.method == "POST":
        try:
            img = decode_upload(request.files.get("image"))
            results = predict_topk(artifact, to_bgr(img), k=3)
            unsure = results[0][2] < MIN_CONF
        except ValueError as exc:
            error = str(exc)
        except Exception:
            app.logger.exception("Prediction failed")
            error = "The image could not be analysed."

    return render_template("index.html", results=results, unsure=unsure,
                           error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)