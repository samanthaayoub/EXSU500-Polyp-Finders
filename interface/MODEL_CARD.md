# Model card — Polyp Explorer interface

**Research and education only. Not a medical device. Not for clinical use.**

## Model and selection

U-Net with a ResNet-18 encoder, implemented with segmentation_models_pytorch 0.5.0.
Encoder initialized from generic ImageNet weights during training. The interface loads the team's
saved weights and never downloads generic weights as a substitute. One checkpoint is selected by
the highest saved validation Dice across seeds 11, 22, 33, 44 and 55 (ties: lowest seed).
Expected selection from supplied results: seed 44, epoch 27. Exact values and hashes are generated
in `model_metadata.json`. This deployment selection is separate from the five-seed study summary.

## Data and evaluation

Kvasir-SEG: 1,000 polyp image/mask pairs. Fixed split: 700 training, 150 validation, 150 test.
Visual-similarity grouping and original mask-area strata were used. Visual grouping reduces
near-duplicate leakage but does not establish patient-level independence. No normal-frame or
external-dataset evaluation was demonstrated. Source data retain their custodians' terms; the
source-code licence does not relicense the dataset or third-party assets.

Five-seed U-Net test summary supplied by the team: Dice 0.8527 ± 0.0054 across seeds,
95% group-bootstrap Dice CI 0.8228–0.8803; IoU 0.7827, precision 0.8792, recall 0.8787.
These are segmentation statistics on the study test set, not diagnostic accuracy or the performance
of this single deployment checkpoint. The app does not calculate correctness for user uploads.

## Inputs and outputs

Colour JPEG/PNG research image. RGB converted, resized by PIL bilinear to 352 × 352, normalized
with ImageNet mean/SD. Sigmoid threshold 0.5. Mask, overlay, independently normalized Grad-CAM,
mean uncalibrated foreground probability, mask area fraction and downloadable files. Inputs with
transparency, grayscale masks, animations, unsupported formats or size-limit violations are rejected.
Valid image files with unexpected content cannot be reliably identified by this app.

## Limitations

May miss entire targets, omit target areas or include false regions. Per-image predictions can vary
substantially by training seed. Only four test images were in the large-mask stratum. Mask-area groups
do not represent physical lesion sizes. Probabilities are uncalibrated and Grad-CAM is not correctness
evidence. Square resizing distorts source aspect ratios as in the study. An empty mask does not rule
out disease. No diagnostic, treatment, screening or real-time performance claims are justified.

## Verification status

Input/preprocessing/integrity checks can run without weights. Full prediction and explanation parity
require the export notebook and a pass from `verify_model.py` in the deployment environment.
Consult `VALIDATION.md` and the generated report rather than assuming this has been done.
