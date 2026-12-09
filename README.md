# EXSU500-Polyp-Finders
AI-based segmentation of colorectal polyps in colonoscopy images

**Team 20:** Samantha Ayoub, Anastasia Kantartzis, Khaled Alhammadi, Aral Mansouri
EXSU 500: Fundamentals of AI in Medicine, McGill University, Fall 2026

**Live demo:** https://exsu500-polyp-finders.streamlit.app

> Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.

> ⚠️ Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.

## Problem
**Task type:** Binary image segmentation
**Input:** A colonoscopy image containing a polyp.
**Output:** A pixel-level mask showing which pixels belong to the polyp.

**Task statement:** Predict a pixel-level segmentation mask delineating colorectal polyps from colonoscopy images, to support polyp localization during colonoscopic examination.

**Why it matters:** Polyp detection varies between endoscopists, and missed polyps can progress to colorectal cancer. Automated segmentation could help make polyp localization more consistent.

## Dataset
- **Kvasir-SEG**: 1,000 colonoscopy images of polyps with ground-truth masks, from Simula Research Laboratory: https://datasets.simula.no/kvasir-seg/
- **Licence/terms:** free for research and educational use; cite the paper below.
- **Citation:** Jha D. et al., "Kvasir-SEG: A Segmented Polyp Dataset," MultiMedia Modeling (MMM), 2020.
- The dataset is **not** included in this repository.

## Getting the data
1. Download the Kvasir-SEG zip from the link above.
2. Save it as `kvasir-seg.zip` in a Google Drive folder at `MyDrive/EXSU500_Kvasir/`.
3. The notebook mounts Drive, unzips the archive and checks that all 1,000 image–mask pairs are present.

## Setup
The project runs in **Google Colab** with a GPU runtime (developed on a Tesla T4).
Runtime → Change runtime type → GPU.

The notebook installs `segmentation-models-pytorch==0.5.0`. All other packages are Colab defaults; the exact versions used are pinned in `requirements.txt`.

## Reproducing the results
Everything is in one notebook, `EXSU500_Kvasir_Project.ipynb`. Run the sections in order:

1. **Data checks.** Unzip and verify the 1,000 pairs; check for size mismatches, empty masks and exact or near-duplicate images (perceptual hashing).
2. **Grouped split.** Near-duplicate images are linked into groups, and whole groups are assigned to **train / validation / test = 700 / 150 / 150** (seed 2026), stratified by polyp size (small < 5% of the image, medium 5–50%, large > 50%). No group crosses splits. Saved as `splits/grouped_split.csv`, and every later step checks that file's hash.
3. **Baseline.** A colour threshold: Otsu threshold on the red-channel ratio.
4. **Classical model.** A random forest on SLIC superpixels, with 24 colour, edge and texture (LBP) features per superpixel (100 trees, max depth 15, balanced class weights). Tuned on validation only. Trained with 5 seeds (11, 22, 33, 44, 55).
5. **Deep model.** A U-Net with an ImageNet-pretrained ResNet-18 encoder, 352×352 input, 0.5 BCE + 0.5 soft Dice loss, AdamW (learning rate 1e-4, weight decay 1e-4), batch size 4, up to 30 epochs with early stopping (patience 7) on validation Dice, and flip/rotation/colour augmentation. Trained with 5 seeds (11, 22, 33, 44, 55).
6. **Frozen protocol.** All 10 trained models, the split and the thresholds are hashed and frozen in `final_evaluation/frozen_protocol.json` **before** the test set is opened.
7. **Single test evaluation.** All models are run once on the 150 held-out test images. Reported: Dice, IoU, precision, recall and HD95, with 95% group-bootstrap confidence intervals and paired differences between models.
8. **Error analysis and interpretability.** Review of the 10 lowest-Dice U-Net test cases, U-Net heatmaps, random-forest feature importance, and results by polyp size.

## Results (held-out test set, n = 150)
Seed mean ± SD across 5 seeds. Dice 95% CI from group bootstrap.

| Model | Dice | Dice 95% CI | IoU |
|---|---|---|---|
| Colour baseline | 0.273 | 0.245–0.304 | 0.174 |
| Random forest | 0.448 ± 0.003 | 0.411–0.486 | 0.323 ± 0.002 |
| U-Net (ResNet-18) | **0.853 ± 0.005** | **0.823–0.880** | **0.783 ± 0.007** |

- U-Net beat the random forest by **+0.40 Dice** (95% CI 0.36–0.45), with higher Dice on 137 of the 150 test images.
- U-Net Dice by polyp size: small 0.80, medium 0.87, large 0.83. Only 4 test images had large polyps.

## Model weights
Trained checkpoints (5 U-Net seeds and 5 random-forest seeds) are kept on Google Drive, not in this repository: [Download model checkpoints](https://drive.google.com/drive/folders/1RGi9MNPRUvTM-ELFBaTvPY80GQC6Go3z)


## Other documents
- [Model card](MODEL_CARD.md)
- [Contributions (CRediT) and Use of Generative AI](CONTRIBUTIONS.md)
- [Licence](LICENSE)
