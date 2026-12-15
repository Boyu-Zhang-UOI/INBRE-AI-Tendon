"""Compare a manual tracing with the pipeline's tracks.

  python analysis/compare_tracing.py <OUTPUT/track_masks.npz> <tracing dir> <out dir> [--pair A,B]

The tracing directory holds
  structures.csv  label,colour,track  one row per traced structure: its paint colour (#rrggbb) and the
                  pipeline track it corresponds to on the seed slice
  slices.csv      slice,file          the stack index of each painted slice and the name of its image
  the images      one per painted slice, the same size as the processed slices, every structure filled
                  in its own colour and everything else black or transparent

For every structure on every painted slice the script takes the IoU with its assigned track and with
the best-overlapping track, and counts, at IoU >= 0.5 (the MOT standard) and at IoU >= 0.3:
  id_correct      painted slices on which the assigned track matches the structure
  id_switches     the best-matching track changes between two consecutive painted slices (both matched)
  lost            painted slices on which no track matches the structure
  fragmentations  the structure goes from matched to unmatched and back
It also lists merges (one track covering >= 20% of two or more painted structures on the same slice)
and gives each structure's volume IoU with its track (intersection over union summed over the painted
slices). With --pair A,B it measures how the two structures turn around each other: the angle of the
vector joining their centroids, relative to the first painted slice, in the tracing and in the tracks.
The slices of the tracing must be among the processed slices (multiples of frameSkip).

Outputs per_slice.csv, per_structure.csv, merges.csv, summary.json and compare.png.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


THRESHOLDS = (0.5, 0.3)
COVER = 0.2          # a track covers a structure if it holds >= 20% of the structure's pixels
COLOUR_TOL = 40      # max distance in RGB from a structure's colour


def load_track_mask(d, t, i):
    """Full-size boolean mask of object i on processed frame t (format as in track_qc.py)."""
    H, W = (int(v) for v in d["shape"])
    m = np.zeros((H, W), bool)
    x0, y0, x1, y1 = (int(v) for v in d["boxes"][t, i])
    n = (y1 - y0) * (x1 - x0)
    if n > 0:
        o = int(d["offsets"][t, i])
        m[y0:y1, x0:x1] = np.unpackbits(d["bits"][o:o + (n + 7) // 8])[:n].reshape(y1 - y0, x1 - x0)
    return m


def read_tracing(path, colours, size):
    """Integer label image: k + 1 where structure k is painted, 0 elsewhere."""
    im = Image.open(path)
    a = np.asarray(im.convert("RGBA")).astype(float)
    if a.shape[:2] != size:
        raise SystemExit(f"{path}: {a.shape[1]} x {a.shape[0]} px, the processed slices are {size[1]} x {size[0]}")
    dist = np.linalg.norm(a[..., None, :3] - colours[None, None], axis=-1)
    lab = dist.argmin(-1) + 1
    lab[(dist.min(-1) > COLOUR_TOL) | (a[..., 3] < 128)] = 0
    return lab


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track_masks")
    ap.add_argument("tracing")
    ap.add_argument("out_dir")
    ap.add_argument("--pair", help="two structure labels, e.g. F09,F10, for the winding comparison")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.track_masks)
    H, W = (int(v) for v in d["shape"])
    ids = [int(v) for v in d["ids"]]
    frame_of = {int(s): t for t, s in enumerate(d["slices"])}

    st = list(csv.DictReader(open(os.path.join(args.tracing, "structures.csv"))))
    labels = [r["label"] for r in st]
    colours = np.array([[int(r["colour"].lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)] for r in st], float)
    track = {r["label"]: ids.index(int(r["track"])) for r in st}       # label -> index into ids
    painted_slices = sorted((int(r["slice"]), r["file"]) for r in csv.DictReader(open(os.path.join(args.tracing, "slices.csv"))))

    per, merges, warnings = [], [], []
    inter, union = {lab: 0 for lab in labels}, {lab: 0 for lab in labels}
    cent_manual, cent_track = {}, {}
    for s, fname in painted_slices:
        if s not in frame_of:
            warnings.append(f"slice {s} ({fname}) was not processed, skipped")
            continue
        t = frame_of[s]
        lab_img = read_tracing(os.path.join(args.tracing, fname), colours, (H, W))
        P = np.stack([load_track_mask(d, t, i) for i in range(len(ids))])
        cover = {}
        for k, lab in enumerate(labels):
            m = lab_img == k + 1
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            cent_manual[lab, s] = (xs.mean(), ys.mean())
            ious = np.array([iou(m, P[i]) for i in range(len(ids))])
            a, b = track[lab], int(ious.argmax())
            inter[lab] += int(np.logical_and(m, P[a]).sum())
            union[lab] += int(np.logical_or(m, P[a]).sum())
            for i in np.nonzero(P[:, ys, xs].sum(1) >= COVER * len(xs))[0]:
                cover.setdefault(int(i), []).append(lab)
            per.append(dict(slice=s, label=lab, track=ids[a], area_manual=int(m.sum()), area_track=int(P[a].sum()),
                            iou=round(float(ious[a]), 3), best_track=ids[b], iou_best=round(float(ious[b]), 3),
                            parts=int(ndi.label(m)[1])))
        for i in range(len(ids)):
            if P[i].any():
                ys, xs = np.nonzero(P[i])
                cent_track[ids[i], s] = (xs.mean(), ys.mean())
        merges += [dict(slice=s, track=ids[i], covers=" ".join(f)) for i, f in cover.items() if len(f) > 1]

    if not per:
        raise SystemExit("no painted structure found on a processed slice")
    with open(os.path.join(args.out_dir, "per_slice.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(per[0]))
        w.writeheader()
        w.writerows(per)
    with open(os.path.join(args.out_dir, "merges.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["slice", "track", "covers"])
        w.writeheader()
        w.writerows(merges)

    rows = []
    for lab in labels:
        rs = [r for r in per if r["label"] == lab]
        if not rs:
            continue
        row = dict(label=lab, track=ids[track[lab]], slices=len(rs), first=rs[0]["slice"], last=rs[-1]["slice"],
                   iou_mean=round(float(np.mean([r["iou"] for r in rs])), 3),
                   volume_iou=round(inter[lab] / union[lab], 3) if union[lab] else 0.0,
                   area_ratio=round(float(np.median([r["area_track"] / r["area_manual"] for r in rs])), 2),
                   merge_slices=sum(1 for e in merges if lab in e["covers"].split()))
        for th in THRESHOLDS:
            k = f"_{int(th * 100)}"
            hit = [r["iou_best"] >= th for r in rs]
            row["id_correct" + k] = sum(r["iou"] >= th for r in rs)
            row["id_switches" + k] = sum(1 for p, q in zip(rs, rs[1:])
                                         if p["iou_best"] >= th and q["iou_best"] >= th and p["best_track"] != q["best_track"])
            row["lost" + k] = len(hit) - sum(hit)
            row["fragmentations" + k] = sum(1 for j in range(1, len(hit)) if hit[j] and not hit[j - 1] and any(hit[:j - 1]))
        rows.append(row)
    with open(os.path.join(args.out_dir, "per_structure.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = dict(painted_slices=len({r["slice"] for r in per}), structure_slices=len(per),
                   iou_mean=round(float(np.mean([r["iou"] for r in per])), 3),
                   volume_iou_mean=round(float(np.mean([r["volume_iou"] for r in rows])), 3),
                   volume_iou_range=[min(r["volume_iou"] for r in rows), max(r["volume_iou"] for r in rows)],
                   area_ratio_median=round(float(np.median([r["area_track"] / r["area_manual"] for r in per])), 2),
                   merge_events=len(merges), warnings=warnings)
    for th in THRESHOLDS:
        k = f"_{int(th * 100)}"
        for m in ("id_correct", "id_switches", "lost", "fragmentations"):
            summary[m + k] = sum(r[m + k] for r in rows)

    winding = {}
    if args.pair:
        A, B = args.pair.split(",")
        for name, C, a, b in (("tracing", cent_manual, A, B), ("tracks", cent_track, ids[track[A]], ids[track[B]])):
            ss = [s for s, _ in painted_slices if (a, s) in C and (b, s) in C]
            if len(ss) > 1:
                v = np.array([[C[a, s][0] - C[b, s][0], C[a, s][1] - C[b, s][1]] for s in ss])
                ang = np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0])))
                winding[name] = dict(zip(ss, (ang - ang[0]).round(1).tolist()))
        summary["winding_total"] = {k: v[max(v)] for k, v in winding.items()}
    json.dump(dict(summary=summary, winding=winding), open(os.path.join(args.out_dir, "summary.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    slices = sorted({r["slice"] for r in per})
    G = np.full((len(labels), len(slices)), np.nan)
    for r in per:
        G[labels.index(r["label"]), slices.index(r["slice"])] = r["iou"]
    fig, ax = plt.subplots(1, 2 if winding else 1, figsize=(11 if winding else 7, 3.6), squeeze=False)
    im = ax[0, 0].imshow(G, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax[0, 0].set_yticks(range(len(labels)), [f"{lab} (track {ids[track[lab]]})" for lab in labels], fontsize=8)
    ax[0, 0].set_xticks(range(len(slices)), slices, fontsize=7, rotation=90)
    ax[0, 0].set_xlabel("Slice")
    for (i, j), v in np.ndenumerate(G):
        if not np.isnan(v) and v < THRESHOLDS[0]:
            ax[0, 0].text(j, i, "×", ha="center", va="center", fontsize=8, color="#b00020")
    ax[0, 0].set_title("IoU with the assigned track (× below 0.5)", fontsize=9)
    fig.colorbar(im, ax=ax[0, 0], fraction=0.03, pad=0.01)
    if winding:
        for name, col in (("tracing", "#257de0"), ("tracks", "#f47230")):
            if name in winding:
                ax[0, 1].plot(list(winding[name]), list(winding[name].values()), "-o", ms=3, lw=2, color=col, label=name)
        ax[0, 1].set_xlabel("Slice")
        ax[0, 1].set_ylabel(f"Angle {args.pair.replace(',', '–')} (°)")
        ax[0, 1].legend(frameon=False, fontsize=8)
        ax[0, 1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "compare.png"), dpi=200)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
