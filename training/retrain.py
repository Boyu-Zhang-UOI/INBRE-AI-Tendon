"""Retrain the detector with labelled slices of a new scan.

Usage:
  python training/retrain.py <slices_dir> [--labels DIR] [--trainset DIR] [--out runs/retrained]

<slices_dir> is the folder written by prepare_new_scan.py: the slice images in
<slices_dir>/images. The corrected boxes are read from --labels (default
<slices_dir>/labels), in YOLO format: one line per box, "class cx cy w h", normalised,
in a file named after the image. A label file whose name only adds a prefix ending in
"-" (as Label Studio does for uploaded images, e.g. 1a2b3c4d-P21_slice00000.txt) is
matched too. All classes are treated as one ("Fiber"); an image without a label file
counts as a slice without fascicles.

Two ways to retrain (see training/README.md):
  --trainset DIR   the recipe tested in the paper (Section 4). DIR is the original
                   training set (images/, labels/, manifest.csv; available from the
                   corresponding author on request). It is split per scan 80/20 as in
                   train_yolo.py, the new slices are added to the training part, and
                   YOLO26-nano is trained from the COCO checkpoint.
  (no --trainset)  the released detector (or --weights) is fine-tuned on the new
                   slices alone; they also serve as the validation set.
Both use 50 epochs, batch 20, image size 640 and seed 42. The weights are written to
<out>/weights/best.pt; point TENDONTRACK_WEIGHTS (script) or CHECKPOINT1 (notebook)
at that file.
"""
import argparse
import csv
import glob
import os
import random
import shutil
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("slices_dir")
ap.add_argument("--labels", help="folder of corrected YOLO label files (default <slices_dir>/labels)")
ap.add_argument("--trainset", help="original training set (images/, labels/, manifest.csv)")
ap.add_argument("--weights", default=os.path.join(REPO, "fiberYOLO26Weights.pt"),
                help="detector to fine-tune when --trainset is not given")
ap.add_argument("--out", default="runs/retrained")
ap.add_argument("--epochs", type=int, default=50)
args = ap.parse_args()

out = os.path.abspath(args.out)
DS = out + "_dataset"
if os.path.isdir(DS):
    shutil.rmtree(DS)
for s in ("train", "val"):
    for sub in ("images", "labels"):
        os.makedirs(f"{DS}/{sub}/{s}", exist_ok=True)


def add(img, lab, split):
    """Copy one image and its labels (class set to 0; no label file = no boxes) into the dataset."""
    name = os.path.splitext(os.path.basename(img))[0]
    shutil.copy(img, f"{DS}/images/{split}/{os.path.basename(img)}")
    lines = []
    if lab and os.path.exists(lab):
        for line in open(lab):
            p = line.split()
            if len(p) >= 5:
                lines.append("0 " + " ".join(p[1:5]))
    open(f"{DS}/labels/{split}/{name}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


LAB = args.labels or f"{args.slices_dir}/labels"
label_files = glob.glob(f"{LAB}/*.txt")
new, unmatched = [], []
for img in sorted(glob.glob(f"{args.slices_dir}/images/*")):
    if not img.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")):
        continue
    stem = os.path.splitext(os.path.basename(img))[0]
    match = [f for f in label_files if os.path.basename(f) in (f"{stem}.txt",) or os.path.basename(f).endswith(f"-{stem}.txt")]
    if not match:
        unmatched.append(stem)
    new.append((img, match[0] if match else None))
if not new:
    raise SystemExit(f"no images found in {args.slices_dir}/images")
if unmatched:
    print(f"warning: no label file for {len(unmatched)} slices (treated as slices without fascicles): {unmatched}")
n_boxes = sum(add(img, lab, "train") for img, lab in new)
print(f"{len(new)} new slices, {n_boxes} boxes")

random.seed(42)
if args.trainset:
    by_scan = {}
    with open(f"{args.trainset}/manifest.csv") as fh:
        for row in csv.DictReader(fh):
            by_scan.setdefault(row["scan"], []).append(row["name"])
    n_train = n_val = 0
    for scan, names in sorted(by_scan.items()):      # per-scan 80/20 split, as in train_yolo.py
        names = sorted(names)
        random.shuffle(names)
        k = max(1, int(round(0.2 * len(names))))
        for i, n in enumerate(names):
            split = "val" if i < k else "train"
            add(f"{args.trainset}/images/{n}.jpg", f"{args.trainset}/labels/{n}.txt", split)
            n_train += split == "train"
            n_val += split == "val"
    print(f"original training set: {n_train} train, {n_val} val")
    start = "yolo26n.pt"
else:
    for img, lab in new:
        add(img, lab, "val")
    start = args.weights
    print(f"fine-tuning {start} on the new slices only")

with open(f"{DS}/data.yaml", "w") as fh:
    fh.write(f"path: {DS}\ntrain: images/train\nval: images/val\nnames:\n  0: Fiber\n")

from ultralytics import YOLO

t0 = time.time()
model = YOLO(start)
model.train(data=f"{DS}/data.yaml", epochs=args.epochs, batch=20, imgsz=640, seed=42,
            project=os.path.dirname(out), name=os.path.basename(out), exist_ok=True, verbose=False)
print(f"training took {time.time() - t0:.0f} s")
print("weights:", f"{out}/weights/best.pt")
