"""Measure the app's real pipeline (tiles + cutoff). Cutoff is judged on val, reported on test.

    python training/evaluate_cloud.py --ccsn ccsn --negatives coco128/images/train2017
"""
import argparse, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cloud_classifier import CloudClassifier
from train_cloud import NAMES, load_splits

ap = argparse.ArgumentParser()
ap.add_argument("--ccsn", required=True)
ap.add_argument("--negatives", required=True)
ap.add_argument("--weights", default="cloud.pt")
args = ap.parse_args()
data = load_splits(args.ccsn, args.negatives)
clf = CloudClassifier(args.weights)

for split in ("val", "test"):
    rows = []
    for image, label in data[split]:
        scores, _ = clf.scores(image)
        top = max(scores, key=scores.get)
        rows.append((NAMES[label], top, scores[top]))
    print(split)
    for cut in (0.25, 0.35, 0.45, 0.55, 0.65):
        clouds = [r for r in rows if r[0] != "other"]
        others = [r for r in rows if r[0] == "other"]
        named = [r for r in clouds if r[1] != "other" and r[2] >= cut]
        right = sum(t == p for t, p, _ in named)
        rejected = sum(p == "other" or s < cut for _, p, s in others)
        print(f"  cutoff {cut}: clouds named {len(named)/len(clouds):.0%}, "
              f"correct when named {right/max(len(named),1):.0%}, "
              f"non-target images rejected {rejected/len(others):.0%}")
