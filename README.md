# TendonTrack

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23180352.svg)](https://doi.org/10.5281/zenodo.23180352)

**TendonTrack** is a semi-automated machine-learning pipeline for identifying, tracking, and 3D reconstruction of tendon fascicles from micro-CT images of rat tails. (Repository: INBRE-AI-Tendon.)

The pipeline takes a sequence of micro-CT scans as input and produces (1) a video of the scans with the fascicles annotated in color and (2) a 3D reconstruction of the tendon fascicles. Object detection is performed with a custom-trained Ultralytics YOLO26 model, and segmentation/tracking with Meta's SAM2.

## Repository contents

| File | Description |
|---|---|
| `TrackingTendonFibers.ipynb` | The main pipeline notebook (run in Google Colab): preprocessing, detection, segmentation, tracking, and 3D reconstruction |
| `DesignValidation.ipynb` | Validation notebook: compares pipeline detections and segmentations against manually annotated ground truth (precision, recall, AP, IoU, Dice) |
| `fiberYOLO26Weights.pt` | Trained YOLO26 weights for tendon fascicle detection |
| `scripts/run_pipeline.py` | Headless port of the pipeline notebook with per-stage timing, for running on a local GPU workstation instead of Colab |
| `training/` | Step-by-step guide and scripts for retraining the detector on a new scan, and the reproducible recipe of the released weights |
| `validation/` | Validation suite that produces the reported metrics, plus its results |
| `analysis/` | Automatic check of the tracks (`track_qc.py`), and the downstream analyses from the paper: fascicle morphometrics, winding, surfaces of selected fascicles, comparison with a manual tracing, and detector adaptation to an unseen scan |
| `LICENSE.txt` | MIT License |

## Prerequisites

- The input data should be a **zip file** containing a sequence of micro-CT slices. **TIFF, BMP, PNG, and JPEG** are accepted (8- or 16-bit); scanner preview files (e.g. `*_spr.tif`) and any frame whose size differs from the stack (the most common image size in the folder) are skipped automatically, so projection and preview images in a scanner export folder do not interfere. The images should be named/ordered numerically, with the first image as the starting point and the last image as the ending point.
- **DICOM or NIfTI data** must first be exported to a stack of TIFF slices, for example in [Fiji](https://fiji.sc): open a DICOM series with *File > Import > Image Sequence...* (choose the folder of `.dcm` files) or a `.nii` volume with *File > Open*, check that the slices are cross-sections of the tendon (if not, use *Image > Stacks > Reslice*), read the voxel size under *Image > Properties* for `MICRONS_PER_PIXEL` and `MICRONS_PER_ZSTEP`, and save with *File > Save As > Image Sequence...* in TIFF format. 16-bit slices are accepted. Native reading of DICOM and NIfTI is planned.
- Detection uses YOLO26's NMS-free head (every detector call passes `nms=False`), as in validation. Recent Ultralytics releases otherwise run YOLO26 through its NMS head, which returns different boxes. Tested with Ultralytics 8.4.120 (the version used for the paper) and 8.4.174.
- The program runs in **Google Colab** and requires a GPU runtime. The free tier of Google Colab provides a T4 GPU, which is sufficient; large datasets may require more runtime than the free tier permits.

To get started, download [`TrackingTendonFibers.ipynb`](https://github.com/Boyu-Zhang-UOI/INBRE-AI-Tendon/blob/main/TrackingTendonFibers.ipynb) and upload it to your Google Drive to run in Google Colab, or open it directly with the "Open in Colab" badge at the top of the notebook.

## Usage

1. Open the notebook in Google Colab.
2. Connect to a GPU: click the drop-down menu next to the "Reconnect" button, choose "Change runtime type", and select a GPU.
3. Run each cell individually (which can help isolate potential errors), or use "Run all". If you use "Run all", check the customizable settings first; they are under the "User Customization" cell near the top of the notebook:
   1. `frameSkip`: process 1 out of every `frameSkip` frames. The default is 4: on the example scan it agreed best with an independent manual tracing, while `frameSkip = 1` let a few masks spread into neighbouring tissue. The best value can differ between scans, so check the tracking video after a run. Set `frameSkip = 1` to process every frame, `2` for every other frame, etc.
   2. `fps`: frames per second of the output video; adjust based on how many frames you are processing.
   3. `SCALE_FACTOR`: size of the output video and annotated frames relative to the input. `SCALE_FACTOR = 1` keeps the input size; `2` doubles it. Keep it at 1 if you will measure the reconstruction, because the micrometre calibration below refers to the original pixel size.
   4. `scale_unit`: unit of the axes in the interactive 3D preview at the end of the notebook: `"microns"`, `"millimeters"`, or `"pixels"`. It does not change the saved files.
   5. `MICRONS_PER_PIXEL`: in-plane voxel size of your scan, in µm per pixel (default 9).
   6. `MICRONS_PER_ZSTEP`: slice spacing of your scan, in µm per slice (default 9). With `MICRONS_PER_PIXEL` it calibrates the point cloud and mesh, which are written in micrometres.
   7. `MESH_TRIM_PERCENTILE`: 0 (default) keeps every surface closed; a value above 0 cuts away the sparsest parts of each surface (see the outputs below).
   8. `START_SLICE`: the slice (0-based index in the input stack) on which the structures are detected and the tracks start. The default 0 tracks forward from the first slice. Any later slice is tracked forward to the end of the stack and then back to the first slice, which helps when the first slices contain artefacts. Choose a slice on which every structure you want to follow is clearly visible: a structure that the detector misses on the seed slice is not tracked at all.
   9. `SEED_BOXES`: optional boxes for the seed slice, used instead of the detector, to remove, move or add seeds. Every run writes the boxes it used to `OUTPUT/seed_boxes.txt` and the seed slice to `OUTPUT/seed_slice.jpeg`. Correct the boxes (in Label Studio, as described in [`training/README.md`](training/README.md), or with any editor of YOLO-format boxes), upload the file and set, for example, `SEED_BOXES = '/content/seed_boxes.txt'`. The format is YOLO's: one box per line, `class cx cy w h`, with the centre, width and height divided by the slice width and height (the class is ignored). The boxes are used as given, without the duplicate removal applied to detector boxes.
4. When the "Upload Input" cell runs, click the "Choose File" button below the cell and select the zip file of your input data.
5. Everything beyond this point runs without user interaction as long as all cells are prompted to run.
6. To retrieve the output, click the folder icon in the left toolbar and open the `OUTPUT` folder, which contains:
   - every annotated frame (`AnnotatedNNNNN.jpeg`),
   - the annotated video at your specified fps,
   - `Point3DReconstruction.ply`: the 3D point cloud of the fascicles in micrometres; the fourth column (`blob_id`) identifies the fascicle each point belongs to,
   - `Mesh3DReconstruction.ply`: one Poisson surface per tracked structure, all in one file; every vertex carries the `blob_id` of its structure, as in the point cloud. With the default `MESH_TRIM_PERCENTILE = 0` the surfaces have no holes (all 30 on the example scan), but they are not strictly watertight: a few edges are shared by more than two triangles. A value above 0 cuts away the sparsest parts of each surface, which opens holes,
   - `points3D.npz`: the segmentation mask of every processed frame (all fascicles combined into one binary mask per frame),
   - `track_masks.npz`: the mask of every track on every processed frame, for checking the tracks (see below),
   - `seed_boxes.txt` and `seed_slice.jpeg`: the seed boxes and the slice they were placed on (see `SEED_BOXES`).

   The `.ply` files can be opened in any application that supports the PLY format (e.g., Blender, MeshLab).

## Checking the tracks

Check the tracks before using the reconstruction. `analysis/track_qc.py` reads `OUTPUT/track_masks.npz` and lists, for every track, centroid jumps and abrupt area changes between consecutive processed slices, tracks that end early or have slices without a mask, masks that split into parts, pairs of tracks whose masks overlap, and tracks whose area grows well beyond its value near the seed slice (a mask spreading slowly into neighbouring tissue changes too little from one slice to the next to be caught otherwise):

```
python analysis/track_qc.py OUTPUT/track_masks.npz qc
```

It prints the flagged tracks and writes `qc/track_events.csv` (one row per flag, with the slice), `qc/track_summary.csv`, `qc/overlap_pairs.csv` and `qc/qc_summary.json`. In Colab, clone this repository in a new cell (`!git clone https://github.com/Boyu-Zhang-UOI/INBRE-AI-Tendon`) and run `!python INBRE-AI-Tendon/analysis/track_qc.py /content/OUTPUT/track_masks.npz /content/qc`. A flag is a reason to look at that track in the annotated frames (`AnnotatedNNNNN.jpeg`, numbered by processed frame; slice = frame × `frameSkip`), not proof of an error: structures that really end, split or merge are flagged too. Track numbers are the `blob_id` values in the point cloud and mesh.

## Adapting the detector to a new scan

The released detector was trained on rat tail scans from one micro-CT system. On a scan of a different kind it may miss structures on the seed slice. For a single run, correcting the seed boxes (`SEED_BOXES`) is enough. To process several scans of a new kind, annotate five to ten slices and retrain the detector, following the step-by-step guide in [`training/README.md`](training/README.md). Annotation and retraining are not part of the tracking notebook.

## Validation

The reported metrics come from the `validation/` suite, which is the authoritative one: `validation/gt_register.py` registers the hand-drawn masks back onto the original image frames and `validation/tendon_eval.py` scores detection and segmentation against them on 30 randomly selected slices. Results and a description of the method are in [`validation/README.md`](validation/README.md).

`DesignValidation.ipynb` is the interactive Colab version of the same check, kept for exploration and visual overlays. It aligns ground truth and prediction by cropping rather than registration, so its numbers differ from the reported ones.

## Analysis

The scripts in `analysis/` reproduce the downstream analyses in the paper from the pipeline's point cloud: per-fascicle cross-sectional area profiles and equivalent diameters, the winding of adjacent fascicles, and the leave-one-scan-out experiment that measures how many labelled slices the detector needs to adapt to a new scan. See [`analysis/README.md`](analysis/README.md).

## Running without Colab

`scripts/run_pipeline.py` runs the same pipeline headlessly on a local CUDA workstation:

```
python scripts/run_pipeline.py <input_dir_with_slices> <output_root>
```

It loads `fiberYOLO26Weights.pt` from this repository and expects the SAM 2 checkpoint at `checkpoints/sam2_hiera_large.pt`; override either path with the `TENDONTRACK_WEIGHTS` and `SAM2_CHECKPOINT` environment variables. The settings (`frameSkip`, `START_SLICE`, `SEED_BOXES`, the calibration and so on) are the constants near the top of the script, with the same names and defaults as in the notebook.

## Troubleshooting

If you encounter an error when importing libraries, it is most likely a runtime issue. To resolve it, click the drop-down to the right of the "RAM and Disk" button, choose "Change runtime type", select **CPU** as the hardware accelerator, and click "Save". Then return to the "Change runtime type" menu, select your desired GPU again, and click "Save". This effectively resets the runtime; you will need to rerun previously run cells, but the error should not persist.

## Declaration of generative AI use

Portions of the code in this repository were developed with the assistance of generative AI tools: GitHub Copilot (code completion in the original pipeline notebook) and Claude by Anthropic (the headless script in `scripts/`, the changes to the pipeline notebook in v1.1, the `validation/`, `training/` and `analysis/` scripts, documentation and releases). All AI-assisted code was reviewed, tested, and edited by the authors, who take full responsibility for the content of this repository.

## License

This project is released under the [MIT License](LICENSE.txt).

## Acknowledgements

This work was supported by the INBRE program, NIH Grant P20GM103408 (National Institute of General Medical Sciences).
