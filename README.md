# EXSU500-Polyp-Finders

AI-based segmentation of colorectal polyps in colonoscopy images.

**Team 20:** Samantha Ayoub, Anastasia Kantartzis, Khaled Alhammadi, Aral Mansouri  
EXSU 500: Fundamentals of AI in Medicine, McGill University, Fall 2026

> Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.

## Problem

**Task:** predict a pixel-level segmentation mask from a polyp-containing colonoscopy image.
The research motivation is to investigate automated delineation of polyp regions. This project
does not establish diagnostic accuracy, clinical safety or performance on normal colonoscopy frames.

## Dataset

- [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/): 1,000 images with reference segmentation masks.
- Citation: Jha D. et al., *Kvasir-SEG: A Segmented Polyp Dataset*, MultiMedia Modeling (MMM), 2020.
- Consult the dataset custodians' licence/terms for research and educational use and attribution.
  The repository's software licence does not relicense the dataset or third-party assets.
- Dataset images are not included. Obtain the original ZIP from the dataset page and retain its
  `images/` and `masks/` folders. The completed Colab workflow uses the archive at
  `/content/drive/MyDrive/EXSU500_Kvasir/kvasir-seg.zip`.

## Study results

Fixed training/validation/test split: **700 / 150 / 150** images. Near-duplicate visual-similarity
groups do not cross splits; this does not establish patient independence. Model selection used
validation data before final test evaluation. RF and U-Net were repeated with five training seeds.

| Model | Test Dice | Dice 95% group-bootstrap CI | Test IoU | Pixel precision | Pixel recall |
|---|---:|---|---:|---:|---:|
| Colour baseline | 0.2732 | 0.2446–0.3041 | 0.1741 | 0.1741 | 0.9973 |
| Random forest | 0.4482 | 0.4107–0.4858 | 0.3231 | 0.4267 | 0.6747 |
| U-Net | 0.8527 | 0.8228–0.8803 | 0.7827 | 0.8792 | 0.8787 |

RF and U-Net values average the image means from all five seeds. Dice SD across seeds was
0.0025 for RF and 0.0054 for U-Net; this is different from the image/group-bootstrap confidence
interval. These are the team's recorded final-test results, not metrics measured by the interface
on arbitrary uploads. U-Net minus RF mean Dice: 0.4045 (paired 95% CI 0.3603–0.4466).

## Educational interface

The [Streamlit interface](interface/README.md) provides masks, overlays, Grad-CAM and an explicitly
uncalibrated foreground probability summary. It uses the saved seed-44, epoch-27 U-Net checkpoint,
selected by validation Dice. Its single-model predictions are separate from the five-seed study table.

**Deployment status:** source and exported model metadata prepared; a live public URL is not yet
available. The browser interface and target hosting environment still require testing.

### Run locally

Use Python 3.11 or 3.12 in an isolated environment. From the repository root:

```sh
python -m pip install -r requirements.txt
python -m streamlit run interface/app.py
```

First supply the exported `unet_weights.pt` in `interface/model_assets/` or configure
`MODEL_WEIGHTS_URL` with the direct HTTPS URL of the team's weight release. The included metadata
contains its expected SHA-256. Missing or mismatched weights produce a setup error, not random predictions.
See [deployment instructions](interface/DEPLOYMENT.md). The weight release has not yet been published.

### Interface verification

```sh
cd interface
python -m unittest discover -s tests -v
```

Thirteen preprocessing, image-handling and integrity checks passed locally. The
[Colab verification report](interface/colab_verification_report.json) records exact agreement on
three fixed validation images and unchanged predictions with Grad-CAM enabled. Repeat parity checks
in the actual deployment environment using private validation probes; do not commit those images.
See [verification status](interface/VALIDATION.md).

## Full-study reproducibility status

The training/evaluation notebook and full saved split/result artifacts still need to be added and
documented before this repository can reproduce the complete study. This interface component is
not a substitute for them. Preserve the existing frozen split, checkpoints and test results; do not
recreate a split or tune models on the already inspected test set to populate this repository.

Remaining repository deliverables include the documented training/evaluation workflow, its recorded
environment, split manifest, final numerical results and figures, external links to the relevant saved
weights, and the team's final contribution and generative-AI disclosures. Each member should commit
their actual contributions under their own account.

## Model documentation and attribution

- [Interface model card](interface/MODEL_CARD.md)
- [Source and method attribution](interface/ATTRIBUTION.md)
- [Contribution and AI-disclosure guidance](interface/CONTRIBUTIONS_AND_AI.md) — the team must complete its actual project-wide statements.
- [Software licence](LICENSE)
