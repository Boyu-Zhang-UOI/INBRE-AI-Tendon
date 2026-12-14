"""Check every track of a run for signs of tracking errors.

Usage:
  python analysis/track_qc.py <OUTPUT/track_masks.npz> <out_dir>

Reads the mask of every track on every processed slice (track_masks.npz, written by
the notebook and by scripts/run_pipeline.py) and flags, per track:

  ends early  no mask on the processed slices after its last slice with a mask
              (with a later seed slice, also before its first one)
  gap         processed slices without a mask between its first and last slice
  jump        the centroid moves more than max(5 px, half the equivalent radius)
              between consecutive processed slices
  area        the area changes by more than a factor of 1.5 between consecutive
              processed slices
  fragment    the second-largest connected part is more than 20% of the mask
  overlap     two tracks share more than 20% of the smaller mask (per pair)
  drift       the area, averaged over 50 slices, rises above 1.25 times its value
              near the seed slice (mean over the 10% of the stack nearest the seed
              slice). This catches a mask that spreads slowly into neighbouring
              tissue, which the slice-to-slice checks miss. (Slow shrinking is not
              flagged: fascicles really do narrow along the tail.)

A flag means "look at this track in the annotated frames", not that the track is
wrong; structures that really end, split or merge are flagged too.

Writes <out_dir>/track_summary.csv (one row per track), track_events.csv (one row
per flag), overlap_pairs.csv, qc_summary.json, and prints the flagged tracks.

load_track_mask() below shows how to read one track's mask from track_masks.npz:
  import numpy as np; from track_qc import load_track_mask
  d = np.load("OUTPUT/track_masks.npz")
  m = load_track_mask(d, t, i)   # boolean mask (H x W) of object d["ids"][i] on slice d["slices"][t]
"""
import argparse
import csv
import json
import os

import cv2
import numpy as np

JUMP_PX, JUMP_RADIUS = 5.0, 0.5      # centroid step: px, and fraction of the equivalent radius
AREA_STEP = 1.5                      # area ratio between consecutive processed slices
FRAGMENT = 0.2                       # second component / mask area
OVERLAP = 0.2                        # intersection / smaller mask
DRIFT_UP = 1.25                      # 50-slice mean area / area near the seed slice
DRIFT_WINDOW, DRIFT_STEP, DRIFT_REF = 50, 10, 0.1   # slices, slices, fraction of the stack


def load_crop(d, t, i):
    """Box (x0, y0, x1, y1) and boolean crop of object i on processed frame t (crop None if empty)."""
    x0, y0, x1, y1 = (int(v) for v in d["boxes"][t, i])
    n = (y1 - y0) * (x1 - x0)
    if n <= 0:
        return (x0, y0, x1, y1), None
    o = int(d["offsets"][t, i])
    crop = np.unpackbits(d["bits"][o:o + (n + 7) // 8])[:n].reshape(y1 - y0, x1 - x0).astype(bool)
    return (x0, y0, x1, y1), crop


def load_track_mask(d, t, i):
    """Full-size boolean mask of object i on processed frame t."""
    H, W = (int(v) for v in d["shape"])
    m = np.zeros((H, W), bool)
    (x0, y0, x1, y1), crop = load_crop(d, t, i)
    if crop is not None:
        m[y0:y1, x0:x1] = crop
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("track_masks")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.track_masks)
    ids, sl = d["ids"], d["slices"]
    seed = int(d["seed_slice"])
    T, N = d["boxes"].shape[:2]
    area = np.zeros((T, N))
    cx = np.full((T, N), np.nan)
    cy = np.full((T, N), np.nan)
    frag = np.zeros((T, N))
    pair = {}                                     # (i, j) -> list of (t, intersection, fraction of the smaller mask)
    for t in range(T):
        crops = [load_crop(d, t, i) for i in range(N)]
        for i, ((x0, y0, x1, y1), c) in enumerate(crops):
            if c is None or not c.any():
                continue
            area[t, i] = c.sum()
            ys, xs = np.nonzero(c)
            cx[t, i], cy[t, i] = xs.mean() + x0, ys.mean() + y0
            _, _, st, _ = cv2.connectedComponentsWithStats(c.astype(np.uint8), connectivity=8)
            parts = np.sort(st[1:, cv2.CC_STAT_AREA])[::-1]
            frag[t, i] = parts[1] / area[t, i] if len(parts) > 1 else 0.0
        for i in range(N):
            (a0, b0, a1, b1), ci = crops[i]
            if ci is None:
                continue
            for j in range(i + 1, N):
                (p0, q0, p1, q1), cj = crops[j]
                if cj is None:
                    continue
                X0, Y0, X1, Y1 = max(a0, p0), max(b0, q0), min(a1, p1), min(b1, q1)
                if X0 >= X1 or Y0 >= Y1:
                    continue
                inter = int((ci[Y0 - b0:Y1 - b0, X0 - a0:X1 - a0] & cj[Y0 - q0:Y1 - q0, X0 - p0:X1 - p0]).sum())
                if inter:
                    pair.setdefault((i, j), []).append((t, inter, inter / max(1.0, min(area[t, i], area[t, j]))))

    # reference window for the drift rule: the 10% of the stack nearest the seed slice
    span = sl.max() - sl.min() + 1
    half = DRIFT_REF * span / 2
    r0 = min(max(sl.min(), seed - half), sl.max() + 1 - 2 * half)
    ref_sel = (sl >= r0) & (sl < r0 + 2 * half)
    windows = [(s, (sl >= s) & (sl < s + DRIFT_WINDOW)) for s in range(int(sl.min()), int(sl.max()) - DRIFT_WINDOW + 2, DRIFT_STEP)]

    events, summary = [], []
    for i in range(N):
        a = area[:, i]
        present = np.nonzero(a > 0)[0]
        oid = int(ids[i])
        if len(present) == 0:
            events.append((oid, int(sl[0]), "ends early", "no mask on any slice"))
            summary.append(dict(track=oid, first_slice="", last_slice="", slices_with_mask=0))
            continue
        first, last = present[0], present[-1]
        if last < T - 1:
            events.append((oid, int(sl[last + 1]), "ends early", f"no mask after slice {sl[last]}"))
        if first > 0:
            events.append((oid, int(sl[first - 1]), "ends early", f"no mask before slice {sl[first]}"))
        gaps = [t for t in range(first, last + 1) if a[t] == 0]
        if gaps:
            events.append((oid, int(sl[gaps[0]]), "gap", f"{len(gaps)} processed slices without a mask between slices {sl[first]} and {sl[last]}"))
        r = np.sqrt(np.maximum(a, 1) / np.pi)
        step = np.hypot(np.diff(cx[:, i]), np.diff(cy[:, i]))
        for t in np.nonzero(step > np.maximum(JUMP_PX, JUMP_RADIUS * r[:-1]))[0]:
            events.append((oid, int(sl[t + 1]), "jump", f"centroid moved {step[t]:.1f} px from slice {sl[t]} (equivalent radius {r[t]:.1f} px)"))
        for t in range(T - 1):
            if a[t] > 0 and a[t + 1] > 0 and not 1 / AREA_STEP <= a[t + 1] / a[t] <= AREA_STEP:
                events.append((oid, int(sl[t + 1]), "area", f"area {a[t]:.0f} -> {a[t + 1]:.0f} px from slice {sl[t]}"))
        for t in np.nonzero(frag[:, i] > FRAGMENT)[0]:
            events.append((oid, int(sl[t]), "fragment", f"second part is {frag[t, i]:.2f} of the mask"))
        ref = a[ref_sel & (a > 0)].mean() if (ref_sel & (a > 0)).any() else np.nan
        wm = [(s, a[m & (a > 0)].mean()) for s, m in windows if (m & (a > 0)).sum() > 0]
        hi = max(wm, key=lambda x: x[1]) if wm else (None, np.nan)
        up = hi[1] / ref
        if up > DRIFT_UP:
            events.append((oid, hi[0], "drift", f"mean area over slices {hi[0]}-{hi[0] + DRIFT_WINDOW - 1} is {up:.2f} times its value near the seed slice"))
        summary.append(dict(track=oid, first_slice=int(sl[first]), last_slice=int(sl[last]),
                            slices_with_mask=len(present), slices_without_mask_inside=len(gaps),
                            area_mean_px=round(float(a[present].mean()), 1), area_near_seed_px=round(float(ref), 1),
                            drift_max=round(float(up), 3),
                            max_step_px=round(float(np.nanmax(step)), 1) if np.isfinite(step).any() else "",
                            slices_fragmented=int((frag[:, i] > FRAGMENT).sum())))
    pairs = []
    for (i, j), L in sorted(pair.items()):
        big = [x for x in L if x[2] > OVERLAP]
        pairs.append(dict(track_a=int(ids[i]), track_b=int(ids[j]), slices_touching=len(L), slices_over_threshold=len(big),
                          first_slice=int(sl[L[0][0]]), last_slice=int(sl[L[-1][0]]),
                          max_fraction=round(max(x[2] for x in L), 3)))
        if big:
            events.append((int(ids[i]), int(sl[big[0][0]]), "overlap",
                           f"shares more than {OVERLAP:.0%} of the smaller mask with track {ids[j]} on {len(big)} processed slices "
                           f"(slices {sl[big[0][0]]}-{sl[big[-1][0]]}, up to {max(x[2] for x in big):.0%})"))
    events.sort(key=lambda e: (e[0], e[1]))

    for name, rows in (("track_summary", summary), ("overlap_pairs", pairs)):
        keys = list(dict.fromkeys(k for r in rows for k in r)) or ["none"]
        with open(f"{args.out_dir}/{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    with open(f"{args.out_dir}/track_events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track", "slice", "flag", "detail"])
        w.writerows(events)
    kinds = {}
    for e in events:
        kinds.setdefault(e[2], set()).add(e[0])
    S = dict(processed_slices=int(T), tracks=int(N), seed_slice=seed,
             flags={k: dict(n=sum(e[2] == k for e in events), tracks=sorted(v)) for k, v in sorted(kinds.items())},
             thresholds=dict(jump_px=JUMP_PX, jump_radius_fraction=JUMP_RADIUS, area_step=AREA_STEP,
                             fragment=FRAGMENT, overlap=OVERLAP, drift_up=DRIFT_UP,
                             drift_window_slices=DRIFT_WINDOW, drift_reference_fraction=DRIFT_REF))
    json.dump(S, open(f"{args.out_dir}/qc_summary.json", "w"), indent=1)

    print(f"{N} tracks on {T} processed slices (seed slice {seed})")
    flagged = sorted({e[0] for e in events})
    if not flagged:
        print("no flags")
    for oid in flagged:
        mine = [e for e in events if e[0] == oid]
        kinds_i = sorted({e[2] for e in mine})
        print(f"track {oid}: " + "; ".join(f"{k} ({sum(e[2] == k for e in mine)})" for k in kinds_i))
        for e in mine[:3]:
            print(f"    slice {e[1]}: {e[2]}, {e[3]}")
        if len(mine) > 3:
            print(f"    ... {len(mine) - 3} more in track_events.csv")


if __name__ == "__main__":
    main()
