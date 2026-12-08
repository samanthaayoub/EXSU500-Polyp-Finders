# EXSU500-Polyp-Finders
AI-based segmentation of colorectal polyps in colonoscopy images

**Team 20:** Samantha Ayoub, Anastasia Kantartzis, Khaled Alhammadi, Aral Mansouri
EXSU 500: Fundamentals of AI in Medicine, McGill University, Fall 2026

## Problem
**Task type:** Image segmentation
**Input:** A colonoscopy image containing a polyp.
**Output:** A pixel-level mask showing which pixels belong to the polyp.

**Task statement:** Predict a pixel-level segmentation mask delineating colorectal polyps from colonoscopy images, to support polyp localization during colonoscopic examination.

**Why it matters:** Polyp detection varies between endoscopists, and missed polyps can progress to colorectal cancer. Automated segmentation could help make polyp localization more consistent.

> ⚠️ Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.

## Dataset
- **Kvasir-SEG** (1,000 polyp images with ground-truth masks), Simula Research Laboratory: https://datasets.simula.no/kvasir-seg/
- **Licence/terms:** free for research and educational use; cite the paper below.
- **Citation:** Jha D. et al., "Kvasir-SEG: A Segmented Polyp Dataset," MultiMedia Modeling (MMM), 2020.
- The dataset is **not** included in this repo. See "Getting the data".

## Getting the data
[Either: run `[download script name]`, OR: download the zip from the link above and unzip it into `data/` so you have `data/Kvasir-SEG/images/` and `data/Kvasir-SEG/masks/`]

## Setup
```
pip install -r requirements.txt
```
[Or: "Run in Google Colab with a GPU runtime"]

## Reproducing the results (run in this order)
1. `[file name]`: create train/validation/test splits ([X]/[Y]/[Z] images, seed [N])
2. `[file name]`: baseline model ([what it is])
3. `[file name]`: classical model ([e.g., random forest])
4. `[file name]`: deep model ([e.g., U-Net with ResNet encoder])
5. `[file name]`: evaluation on the held-out test set, with bootstrap 95% CIs
6. `[file name]`: figures

## Results (held-out test set, n = [Z])
| Model | Dice (95% CI) | IoU (95% CI) |
|---|---|---|
| [Baseline] | [ ] | [ ] |
| [Classical] | [ ] | [ ] |
| [Deep model] | [ ] | [ ] |

## Model weights
[Link to Google Drive / Hugging Face if larger than 100 MB, or "included in `models/`"]

## Other documents
- [Model card](MODEL_CARD.md)
- [Contributions (CRediT) and Use of Generative AI](CONTRIBUTIONS.md)
- [Licence](LICENSE)
