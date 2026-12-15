# Analysis

Scripts behind the downstream analyses in the paper: the check of the tracks, fascicle morphometrics (Figure 4), fascicle winding (Figure 3B), the surfaces of the confirmed fascicles (Figures 1F and 3A) and the cost of adapting the detector to an unseen scan (Figure 5). `track_qc.py` reads `OUTPUT/track_masks.npz`; morphometrics, winding and surfaces take the pipeline's `OUTPUT/Point3DReconstruction.ply`, in which every point carries its fascicle id (`blob_id`) and coordinates are in micrometres.

| Script | Paper | Input | Output |
|---|---|---|---|
| `morphometrics.py` | Figure 4, Section 3 | point cloud | per-fascicle area profiles, equivalent diameters (`fascicle_diameters.csv`), fascicle count along the tendon |
| `winding.py` | Figure 3B, Section 3 | point cloud | the fascicle pair that rotates most around each other, its angle profile, `<prefix>_best.txt` |
| `render_winding_pair.py` | Figure 3B | point cloud + `_best.txt` | tube renders of the two centerlines |
| `track_qc.py` | tracking check | `OUTPUT/track_masks.npz` | flagged tracks: centroid jumps, abrupt area changes, early ends and gaps, split masks, overlapping pairs, slow area growth (see the main README) |
| `compare_tracing.py` | tracking validation, Section 3, Supplementary Fig. S1 | `OUTPUT/track_masks.npz` + a manual tracing | per traced structure and slice: IoU with its track, identity switches, lost tracks, fragmentations, merges, volume IoU; with `--pair`, the winding of two structures in the tracing and in the tracks |
| `mesh_fascicles.py` | Figures 1F, 3A | point cloud | the pipeline's surfaces rebuilt with chosen structures left out (same meshing and colours as `Mesh3DReconstruction.ply`) |
| `loso_train.py` | Figure 5, Section 4 | training set from `../training/sample_prelabel.py` | detector retrained with one scan withheld, plus k of its slices (`--seed` for repeated runs) |
| `loso_eval.py` | Figure 5, Section 4 | validation slices (see `../validation/`) | per-scan detection metrics |

## Reproducing the paper's numbers

For the 727-slice example stack (`scripts/run_pipeline.py`, default settings), an expert marked blob ids 23, 28 and 29 as non-tendon structures.

```bash
python analysis/morphometrics.py RUN/OUTPUT/Point3DReconstruction.ply out --exclude 23,28,29
# mean equivalent diameter (um): 198.9 +/- 46.1  (n=27, range 123-298); segment 6444 um long
python analysis/winding.py RUN/OUTPUT/Point3DReconstruction.ply out/twist
# BEST 16,17: 73 deg in window z[100.0,252.0], total -148 deg
python analysis/render_winding_pair.py RUN/OUTPUT/Point3DReconstruction.ply out/tube 16 17
python analysis/mesh_fascicles.py RUN/OUTPUT/Point3DReconstruction.ply out/Mesh_27_fascicles.ply --exclude 23,28,29
# mesh: 27 surfaces, 815024 vertices, 1629136 faces
```

Figure 3B is `out/tube_side.png`: the whole shared length of the pair, with the axial axis shown at 0.35 of its true length (`--z-display`). Add the window from `_best.txt` (`16 17 100 252`) to show only the fastest-turning stretch. `render_winding_pair.py` needs Open3D with offscreen rendering. Figures 1F and 3A show `out/Mesh_27_fascicles.ply`, the untrimmed surfaces of the 27 confirmed fascicles.

The tracking validation compares the run with the manual tracing of ten structures on every 20th slice, deposited with the example scan (Zenodo):

```bash
python analysis/compare_tracing.py RUN/OUTPUT/track_masks.npz tracing out/tracing --pair F09,F10
# id_correct_50: 322 of 342, id_correct_30: 342, id_switches: 0, lost_50: 20, volume IoU 0.77 (0.65-0.84)
```

Figure 5 retrains the detector with each of the four scans that have test slices withheld in turn, adds back k of its slices, and repeats this with five seeds:

```bash
for seed in 0 1 2 3 4; do for scan in P21_1 P21_4 P50_1 P50_3sr; do for k in 0 5 10 20 40; do
  python analysis/loso_train.py $scan $k --seed $seed
  python analysis/loso_eval.py ~/tendon/runs/loso_${scan}_k${k}_s${seed}/weights/best.pt loso_${scan}_k${k}_s${seed}
done; done; done
python analysis/loso_eval.py fiberYOLO26Weights.pt shipped    # the released detector, for comparison
```

`loso_eval.py` scores every model on all test slices and writes one JSON per model to `out_loso/`; Figure 5A plots, for each withheld scan, the mean and SD over the five seeds of the AP on that scan. Expected AP (mean ± SD, five seeds; `P50_3sr` is scored on the P50_3 HR test slices):

| Withheld scan | k = 0 | k = 5 | k = 10 | k = 20 | k = 40 |
|---|---|---|---|---|---|
| P21_1 | 0.88 ± 0.04 | 0.89 ± 0.06 | 0.86 ± 0.04 | 0.93 ± 0.03 | 0.93 ± 0.01 |
| P21_4 | 0.84 ± 0.03 | 0.84 ± 0.03 | 0.86 ± 0.05 | 0.89 ± 0.01 | 0.89 ± 0.01 |
| P50_1 | 0.17 ± 0.10 | 0.70 ± 0.04 | 0.70 ± 0.02 | 0.73 ± 0.04 | 0.75 ± 0.02 |
| P50_3 | 0.70 ± 0.02 | 0.73 ± 0.01 | 0.73 ± 0.03 | 0.73 ± 0.03 | 0.73 ± 0.04 |

Without `--seed`, `loso_train.py` runs as in v1.0.x (one run, seed 42). Each retraining takes about 90 s on one RTX 4000 Ada. The training images and labels are not in this repository; they are available from the corresponding author on request, as are the validation slices. Both LOSO scripts look for them under `$TENDON_HOME` (default `~/tendon`), in the layout used by `training/` and `validation/`.
