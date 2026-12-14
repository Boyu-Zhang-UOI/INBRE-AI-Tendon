"""Pick slices of a new scan for annotation and pre-label them with the current detector.

Usage:
  python training/prepare_new_scan.py <slice_dir> <out_dir> [--n 10] [--weights fiberYOLO26Weights.pt]

Reads the scan's slices the way the pipeline does (TIFF/BMP/PNG/JPEG; scanner previews
and odd-sized frames skipped), takes --n slices evenly spaced through the stack,
preprocesses them exactly as the pipeline does (16-bit values divided by 256, saved as
JPEG, then the 3x3 sharpening kernel), and runs the detector on them as the pipeline
does (nms=False, confidence >= 0.25, near-duplicate boxes removed at IoU 0.7).

Writes, ready to correct in Label Studio (see training/README.md):
  <out_dir>/images/<scan>_slice<NNNNN>.jpg   the preprocessed slices
  <out_dir>/labels/<scan>_slice<NNNNN>.txt   the detector's boxes in YOLO format (0 cx cy w h, normalised)
  <out_dir>/classes.txt                      one class, "Fiber"
"""
import argparse
import os
from collections import Counter

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("slice_dir")
ap.add_argument("out_dir")
ap.add_argument("--n", type=int, default=10, help="number of slices to annotate (5-10 is usually enough)")
ap.add_argument("--weights", default=os.environ.get("TENDONTRACK_WEIGHTS", os.path.join(REPO, "fiberYOLO26Weights.pt")))
ap.add_argument("--conf", type=float, default=0.25)
args = ap.parse_args()

EXTS = (".tif", ".tiff", ".bmp", ".png", ".jpg", ".jpeg")
files = sorted(f for f in os.listdir(args.slice_dir) if f.lower().endswith(EXTS) and "_spr" not in f.lower())
sizes = {}
for f in files:
    try:
        sizes[f] = Image.open(os.path.join(args.slice_dir, f)).size
    except Exception:
        print("skipping unreadable:", f)
ref = Counter(sizes.values()).most_common(1)[0][0]
files = [f for f in files if sizes.get(f) == ref]
pick = sorted(set(np.round(np.linspace(0, len(files) - 1, args.n)).astype(int)))
scan = os.path.basename(os.path.normpath(args.slice_dir)).replace(" ", "_")
print(f"{len(files)} slices of size {ref}; annotating slices {pick}")

os.makedirs(f"{args.out_dir}/images", exist_ok=True)
os.makedirs(f"{args.out_dir}/labels", exist_ok=True)
open(f"{args.out_dir}/classes.txt", "w").write("Fiber\n")
kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])


def dedup_boxes(xyxy, conf, iou_thr=0.7):
    """As in the pipeline: of two boxes with IoU >= iou_thr keep the higher-confidence one."""
    keep = []
    for i in np.argsort(-np.asarray(conf)):
        a = xyxy[i]
        dup = False
        for j in keep:
            b = xyxy[j]
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if union > 0 and inter / union >= iou_thr:
                dup = True
                break
        if not dup:
            keep.append(int(i))
    return keep


yolo = YOLO(args.weights)
for i in pick:
    name = f"{scan}_slice{i:05d}"
    path = f"{args.out_dir}/images/{name}.jpg"
    image = Image.open(os.path.join(args.slice_dir, files[i]))
    if image.mode in ["I;16", "I"]:
        image = Image.fromarray((np.array(image, dtype=np.uint16) / 256).astype(np.uint8))
    image.convert("RGB").save(path, "JPEG", quality=95)            # pipeline stage 1
    cv2.imwrite(path, cv2.filter2D(cv2.imread(path), -1, kernel))   # pipeline stage 2
    r = yolo(path, nms=False, verbose=False)[0]
    xyxy, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    sel = np.nonzero(conf >= args.conf)[0]
    keep = [sel[k] for k in dedup_boxes(xyxy[sel], conf[sel])]
    H, W = cv2.imread(path).shape[:2]
    with open(f"{args.out_dir}/labels/{name}.txt", "w") as fh:
        for x1, y1, x2, y2 in xyxy[keep]:
            fh.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
    print(f"{name}: {len(keep)} boxes")
print(f"done: correct the boxes in {args.out_dir} (training/README.md), then run training/retrain.py")
