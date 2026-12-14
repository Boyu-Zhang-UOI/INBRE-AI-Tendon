# Training

This folder has two parts: a step-by-step guide for retraining the detector on a
new kind of scan (`prepare_new_scan.py`, `retrain.py`), and the reproducible recipe
behind the released weights `fiberYOLO26Weights.pt` (`sample_prelabel.py`,
`train_yolo.py`, `manifest.csv`).

## Retraining the detector for a new scan, step by step

The detector only has to put a box on every structure of the seed slice; SAM2 does
the segmentation and tracking without any training. Retrain when the detector misses
structures or boxes the wrong ones on scans of a new kind. On scans withheld from
training, the released recipe reached AP 0.70-0.88 on three of four scans without
retraining; on the fourth, five annotated slices raised AP from 0.17 to 0.70 (paper,
Section 4). For a single run it is quicker to correct the seed boxes instead
(`SEED_BOXES`, see the main README).

Annotation runs on your own computer (Label Studio); the scripts below run on any
machine with the pipeline's Python packages, including Colab
(`!git clone https://github.com/Boyu-Zhang-UOI/INBRE-AI-Tendon`, then `!python ...`).

1. **Pick and pre-label slices.** Put the scan's slices in a folder, as for the
   pipeline, and run

   ```
   python training/prepare_new_scan.py /path/to/slices newscan --n 10
   ```

   This takes 10 slices evenly spaced through the stack (5 to 10 is usually enough),
   preprocesses them exactly as the pipeline does, and runs the current detector on
   them. It writes `newscan/images/*.jpg`, the detector's boxes in
   `newscan/labels/*.txt` (YOLO format) and `newscan/classes.txt`.

2. **Correct the boxes in Label Studio.** Install and start it
   (`pip install label-studio`, then `label-studio start`; it opens in the browser).
   Create a project, choose the labelling template *Object Detection with Bounding
   Boxes*, and replace its labels with a single label, `Fiber`. Import the images from
   `newscan/images`. To start from the detector's boxes rather than an empty slice,
   import `newscan/labels` as pre-annotations with Label Studio's YOLO import tool
   (`label-studio-converter import yolo`; see the Label Studio documentation on
   importing YOLO annotations). Then, on every slice:
   - draw a box around every fascicle, including small ones and those at the edge;
     unboxed fascicles teach the detector to ignore them;
   - delete boxes on anything that is not a fascicle;
   - make each box enclose the whole fascicle and little else.

   Export the project in *YOLO* format and unzip it, for example to `newscan_export/`.

3. **Retrain.** There are two ways.

   - *As in the paper (recommended).* Request the original training set from the
     corresponding author and add your slices to it:

     ```
     python training/retrain.py newscan --labels newscan_export/labels --trainset /path/to/trainset
     ```

     This trains YOLO26-nano from the COCO checkpoint on the original training set
     (split per scan 80/20, as in `train_yolo.py`) plus your slices, for 50 epochs.
     It takes about 90 s on one RTX 4000 Ada GPU (85 s in our test)
     [TO DO: time on a Colab T4].

   - *Without the original training set.* Fine-tune the released detector on your
     slices alone:

     ```
     python training/retrain.py newscan --labels newscan_export/labels
     ```

     This is quicker (about 30 s on the same GPU) but adapts less. In a test on
     the scan withheld in the paper (P50_1), starting from a detector trained
     without that scan and using the same five slices, fine-tuning raised AP on its
     ten test slices from 0.12 to 0.51, and the recommended way reached 0.59 (one
     training run each).

   Both write the new weights to `runs/retrained/weights/best.pt` (`--out` changes
   the folder). `retrain.py` matches each image to its label file by name, also when
   Label Studio has added a prefix such as `1a2b3c4d-` to the file name.

4. **Use the new weights.** In the notebook, upload `best.pt` and, in the *Model
   setup* cell, set `CHECKPOINT1 = "/content/best.pt"`. For `scripts/run_pipeline.py`,
   set `TENDONTRACK_WEIGHTS=/path/to/best.pt`. Then run the pipeline and check the
   seed slice (`OUTPUT/seed_slice.jpeg` with `OUTPUT/seed_boxes.txt`, or the first
   annotated frame) and the tracks (`analysis/track_qc.py`, see the main README).

## The released weights

### Dataset

200 slices sampled at even, jittered intervals (seed 42) along five micro-CT
scans: P21(1), P21(4) and the P50_3 SR reconstruction (45 each), P50_1 (40) and
P21(3) (25), with all validation slices excluded by index. `manifest.csv`
records every training image's source scan, slice index, and prelabel count.
Slices were converted to 8 bits with a 0.5–99.5 percentile contrast stretch and
sharpened by subtracting their 3×3 Laplacian (`sample_prelabel.py`). This is
close to, but not the same as, the pipeline's preprocessing (16-bit values
divided by 256 and an 8-neighbour sharpening kernel); the detector is evaluated
on pipeline-preprocessed slices (`../validation/`).

Bounding-box labels were produced by the previous detector (trained on manual
annotations) and used without manual correction: model-assisted labeling
(`sample_prelabel.py`, confidence ≥ 0.25; mean 44.3 boxes/slice).

### Recipe

`train_yolo.py`: YOLO26-nano from the COCO-pretrained checkpoint, 50 epochs,
batch 20, imgsz 640, default Ultralytics augmentation, seed 42, per-scan 80/20
train/val split (160/40). Ultralytics 8.4.120, PyTorch 2.13.0+cu126, single
NVIDIA RTX 4000 Ada.

### Results

Held-out prelabel val split: mAP50 0.821, mAP50-95 0.726, P 0.801, R 0.755.
On the 30 independently hand-annotated validation slices (see `../validation/`,
detections de-duplicated as in the pipeline): detection P 0.914, R 0.850,
F1 0.879, AP 0.815; segmentation via SAM2 global IoU 0.637 ± 0.082,
Dice 0.775 ± 0.061; per-fascicle matched IoU 0.488 ± 0.135, 506/528 fascicles
recovered (95.8%).
