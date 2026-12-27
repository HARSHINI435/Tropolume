# Tropolume: Cloud Type Identification

## Install
1. Back up your project.
2. Copy everything in this zip into the folder that contains app.py and final.pt.
   It replaces app.py and templates/object_detection.html.

## Run (Windows, Command Prompt, Python 3.10)
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python app.py
Open http://127.0.0.1:5000 and upload a sky photo. No new packages are needed.

## Files
- cloud.pt: YOLOv8s-cls, 8 cloud types plus "other"
- cloud_classifier.py: whole image + 4 regions; cutoff MIN_CONFIDENCE = 0.45; descriptions
- app.py: loads cloud.pt beside final.pt; a cloud error never hides the weather result
- templates/object_detection.html: both results, Tropolume style, mobile friendly
- training/: scripts to retrain and to measure accuracy

## Measured accuracy (CCSN photos held back from training)
- Model alone, 9 classes including "other": 55.4% on 323 images
- In the app, at the 0.45 cutoff: names a type for 63% of cloud photos and is
  right for 63% of those; rejects 89% of non-target images
- Second training stage: train_cloud.py --init cloud.pt --lr 1e-4 --epochs 8 --out cloud2.pt
  (adds scenery to the bottom of training photos); cloud.pt here is that result
- Known weakness: photos with buildings or trees are often rejected

## Data
CCSN (Zhang et al., 2018, CloudNet, doi:10.1029/2018GL077787), taken from the
GitHub copy Callmewuxin/CCSN_dataset. License not confirmed: check before publishing.
