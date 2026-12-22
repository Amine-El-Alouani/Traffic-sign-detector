# Traffic Sign Recognition

An academic traffic-sign recognition system built with Flask, OpenCV, HOG features,
and a balanced linear SVM. It recognises 43 German Traffic Sign Recognition Benchmark
(GTSRB) classes and provides calibrated confidence and Top-3 predictions.

## Recognition pipeline

`image -> sign crop -> 32 x 32 resize -> CLAHE -> HOG + colour histogram -> LinearSVM -> Top-3`

The training procedure uses GTSRB region-of-interest crops and augmentation for loose
crops, off-centre placement, rotation, brightness, and blur. Validation is performed
with a track-disjoint split: frames from the same physical sign are kept together.
Confidence is calibrated with temperature scaling on the validation set.

## Final evaluation

| Metric | Result |
|---|---:|
| Track-disjoint validation accuracy | 88.59% |
| Official GTSRB test accuracy | 87.56% |
| Accuracy at confidence >= 50% | 92.12% |
| Accuracy at confidence >= 90% | 98.77% |

The system deliberately answers "Low confidence" when the Top-1 probability is below
50%, instead of presenting an uncertain guess as a certain result.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python download_data.py
python train_model.py --model linear --aug 1
python evaluate_model.py
python app.py
```

Open `http://127.0.0.1:8080`.

The retraining command requires Kaggle access through `kagglehub`. A retrained
`model.joblib` is included in the repository, so the web application can run without
redownload or retraining.

## API

`POST /api/predict` accepts a multipart file field named `image` and returns the
Top-1 prediction, Top-3 rankings, confidence values, and an uncertainty flag.

`GET /health` reports the application and model status.

## Experimental whole-scene scan

The **Whole scene (Experimental)** tab uses OpenCV HSV colour masks and contour
geometry to propose red, blue, and yellow sign-like regions. Each proposed crop is
then passed to the existing classifier; the classifier weights and training remain
unchanged. The interface displays candidate boxes and per-crop predictions.

This classical-computer-vision proposal stage is a prototype, not a validated traffic
sign detector. It can miss small, occluded, faded, or atypically coloured signs, and
may include false candidates. Evaluate detection separately from classification
before drawing conclusions about road-scene performance.