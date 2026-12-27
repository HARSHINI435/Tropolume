"""Train the cloud-type model (cloud.pt). It never touches final.pt.

Data: CCSN ground-based cloud photos, plus an "other" class so the app can say
"Cloud type could not be identified" (CCSN types we don't support, everyday
photos from coco128, and generated cloudless skies).

    git clone https://github.com/Callmewuxin/CCSN_dataset ccsn
    # unzip coco128.zip (github.com/ultralytics/assets/releases) next to it
    python training/train_cloud.py --ccsn ccsn --negatives coco128/images/train2017
"""
import argparse, glob, hashlib, os, random, time

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms as T
from ultralytics import YOLO
from ultralytics.yolo.data.augment import classify_transforms

# CCSN folder -> class name
TYPES = {"Ac": "altocumulus", "As": "altostratus", "Cb": "cumulonimbus",
         "Ci": "cirrus", "Cu": "cumulus", "Ns": "nimbostratus",
         "Sc": "stratocumulus", "St": "stratus"}
NAMES = sorted(TYPES.values()) + ["other"]


def clear_sky(rng):
    """A plain blue / grey / dusk gradient with no clouds."""
    top, bottom = rng.choice([((40, 100, 200), (170, 210, 245)),
                              ((80, 150, 230), (200, 225, 250)),
                              ((60, 70, 130), (250, 160, 90)),
                              ((10, 40, 110), (90, 150, 220))])
    t = np.linspace(0, 1, 256)[:, None, None]
    img = np.array(top) * (1 - t) + np.array(bottom) * t
    img = np.repeat(img, 256, axis=1) + np.random.normal(0, 2, (256, 256, 3))
    return Image.fromarray((img + rng.uniform(-15, 15)).clip(0, 255).astype("uint8"))


def add_foreground(im, scenes):
    """Cover the bottom of a sky photo with scenery, as in real user photos."""
    w, h = im.size
    band = int(h * random.uniform(0.2, 0.45))
    scene = random.choice(scenes)
    im = im.copy()
    im.paste(scene.crop((0, scene.height - band, scene.width, scene.height)), (0, h - band))
    return im


def load_splits(ccsn, negatives, seed=0):
    rng = random.Random(seed)
    np.random.seed(seed)
    seen, groups = set(), {}

    def unique(paths):
        out = []
        for p in sorted(paths):
            digest = hashlib.md5(open(p, "rb").read()).hexdigest()
            if digest not in seen:          # exact duplicates would leak across splits
                seen.add(digest)
                out.append(p)
        return out

    for code, name in TYPES.items():
        groups.setdefault(name, []).extend(unique(glob.glob(f"{ccsn}/{code}/*.jpg")))
    other = []
    for code in ("Cc", "Cs", "Ct"):
        files = unique(glob.glob(f"{ccsn}/{code}/*.jpg"))
        other += rng.sample(files, min(40, len(files)))
    other += unique(glob.glob(f"{negatives}/*.jpg"))
    other += [clear_sky(rng) for _ in range(100)]
    groups["other"] = other

    splits = {"train": [], "val": [], "test": []}
    for name, items in groups.items():
        rng.shuffle(items)
        a, b = int(0.7 * len(items)), int(0.85 * len(items))
        for split, part in zip(splits, (items[:a], items[a:b], items[b:])):
            for x in part:
                im = x if isinstance(x, Image.Image) else Image.open(x)
                splits[split].append((im.convert("RGB").resize((256, 256)), NAMES.index(name)))
    return splits


@torch.no_grad()
def evaluate(model, data, tf):
    model.eval()
    pred, true = [], [y for _, y in data]
    for i in range(0, len(data), 64):
        x = torch.stack([tf(np.asarray(im)[:, :, ::-1]) for im, _ in data[i:i + 64]])  # tf wants BGR
        pred += model(x).argmax(1).tolist()
    return float(np.mean(np.array(pred) == np.array(true))), pred, true


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccsn", required=True)
    ap.add_argument("--negatives", required=True)
    ap.add_argument("--base", default="yolov8s-cls.pt")
    ap.add_argument("--init", help="fine-tune an existing cloud.pt with foreground scenery")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--out", default="cloud.pt")
    ap.add_argument("--max-seconds", type=float, default=1e9, help="stop early; rerun to resume")
    args = ap.parse_args()
    random.seed(1)
    start = time.time()
    torch.manual_seed(0)
    data = load_splits(args.ccsn, args.negatives)
    val_tf = classify_transforms(args.imgsz)    # same preprocessing as predict()
    aug = T.Compose([T.RandomResizedCrop(args.imgsz, scale=(0.5, 1.0)),
                     T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2),
                     T.ToTensor()])

    model = YOLO(args.init or args.base).model.float()
    head = model.model[-1]
    if not args.init:
        head.linear = nn.Linear(head.linear.in_features, len(NAMES))
    other = NAMES.index("other")
    scenes = [im for im, y in data["train"] if y == other]  # training split only
    for p in model.parameters():
        p.requires_grad = True
    model.names = dict(enumerate(NAMES))
    model.yaml["nc"] = len(NAMES)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    counts = np.bincount([y for _, y in data["train"]])
    weights = torch.tensor((counts.mean() / counts) ** 0.5, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)

    state = args.out + ".state"
    epoch, best = 0, 0.0
    if os.path.exists(state):
        s = torch.load(state)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); epoch, best = s["epoch"], s["best"]

    last = 0
    while epoch < args.epochs and time.time() - start + last < args.max_seconds:
        t0 = time.time()
        model.train()
        order = random.Random(epoch).sample(range(len(data["train"])), len(data["train"]))
        for i in range(0, len(order) - 31, 32):
            batch = [data["train"][j] for j in order[i:i + 32]]
            x = torch.stack([aug(add_foreground(im, scenes) if args.init and c != other
                                 and random.random() < 0.5 else im) for im, c in batch])
            y = torch.tensor([c for _, c in batch])
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        epoch += 1
        acc = evaluate(model, data["val"], val_tf)[0]
        if acc >= best:
            best = acc
            torch.save({"model": model, "train_args": {"task": "classify", "imgsz": args.imgsz}}, args.out)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "best": best}, state)
        last = time.time() - t0
        print(f"epoch {epoch} loss {loss.item():.3f} val {acc:.3f} best {best:.3f} {last:.0f}s", flush=True)

    if epoch >= args.epochs:
        model = torch.load(args.out)["model"]
        acc, pred, true = evaluate(model, data["test"], val_tf)
        print(f"\nTEST accuracy {acc:.3f} on {len(true)} images")
        for k, name in enumerate(NAMES):
            tp = sum(p == k == t for p, t in zip(pred, true))
            print(f"  {name:14s} recall {tp / max(true.count(k), 1):.2f}  "
                  f"precision {tp / max(pred.count(k), 1):.2f}  n={true.count(k)}")


if __name__ == "__main__":
    main()
