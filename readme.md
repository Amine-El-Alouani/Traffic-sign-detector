# Traffic Sign Recognition (GTSRB) - HOG + SVM

Pipeline: crop sign -> 32x32 -> CLAHE contrast normalisation -> HOG
(+ small colour descriptor) -> linear SVM / RBF SVM / Random Forest -> class + confidence.

```bash

pip uninstall -y opencv-python
pip install opencv-python-headless
sudo apt update && sudo apt install -y libgl1
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS / WSL

pip install -r requirements.txt
python download_data.py          # GTSRB -> ./data/gtsrb  (needs Kaggle access)
python train_model.py            # fast linear SVM  (--model rbf | rf for others)
python evaluate_model.py         # official test set, confusion matrix in ./reports
python app.py                    # http://127.0.0.1:8080
```

Key choices
- Training uses the ROI crop of every sign plus augmented copies (loose/off-centre crops,
  rotation, brightness) so it matches what a user crops in the web UI.
- Validation split is by physical sign (track), not by image, so the score is honest.
- Confidence is temperature-calibrated on validation; the app answers "not sure" below 50%.
- `python evaluate_model.py --no-roi` shows how much accuracy drops without cropping.