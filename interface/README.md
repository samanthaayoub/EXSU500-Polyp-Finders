# Polyp Explorer — EXSU500 interface

Research and educational prototype. **Not a medical device. Not for clinical use.**

A Streamlit interface for the team's frozen Kvasir-SEG U-Net. It provides a binary mask,
overlay, Grad-CAM and an explicitly uncalibrated mean foreground probability. It does not
train a model or estimate Dice for an unannotated upload. The application cannot tell
whether an arbitrary uploaded photo is a colonoscopy image.

## Start here

**Update:** the team's model bundle has been received. The included `model_assets/model_metadata.json`
identifies seed 44 / epoch 27 and `colab_verification_report.json` records successful parity on three
validation images. No further export or training is needed for this bundle. Continue with deployment
steps in `DEPLOYMENT.md`; full browser testing is still outstanding. The weights are deliberately
separate from the GitHub source ZIP.

1. Open `Export_Interface_Bundle.ipynb` in Google Colab and run its cells in order.
   Mount your own Drive containing `EXSU500_Kvasir`. No training cells are run.
2. The exporter verifies the five saved checkpoints against `frozen_protocol.json`,
   selects by validation Dice only, and exports one checkpoint. The recorded runs imply
   seed 44, epoch 27; the exporter checks the actual files instead of hard-coding that result.
3. The notebook checks CPU predictions against the original model on three fixed validation
   images and checks that Grad-CAM does not change predictions. It saves a report.
4. Download `model_bundle.zip`. Put its two files in this app's `model_assets/` directory.
   Keep the weights out of Git commits. Do not upload the private validation probe images.
5. Follow `DEPLOYMENT.md` to run locally and publish the app from GitHub.

The original supplied notebook remains unchanged. This folder is an **interface component**,
not a replacement for the full training/evaluation repository required by the course.

## Exact inference contract

- `segmentation_models_pytorch` 0.5.0 U-Net, ResNet-18 encoder, 3 input channels and 1 output logit.
- Weights from the team's saved checkpoint; no pretrained download at app startup.
- PIL RGB conversion then bilinear resize to 352 × 352; no EXIF rotation (as in the notebook).
- Float32 division by 255; ImageNet mean `[0.485, 0.456, 0.406]`, SD `[0.229, 0.224, 0.225]`.
- Sigmoid then threshold `>= 0.5`; no postprocessing and no adjustable threshold.
- Grad-CAM at `encoder.layer4`; mean logit over detached predicted foreground. Empty predictions
  use the highest-logit pixel. ReLU, bilinear upsampling, then independent per-image min-max scaling.
- No random-weight fallback. Missing or mismatched artifacts produce a setup/error message.

## Results displayed in the app

The sidebar describes the completed **five-seed study**, not this one checkpoint:
150 held-out images, mean Dice 0.8527, seed SD 0.0054, group-bootstrap 95% CI 0.8228–0.8803.
These figures are transcribed from the supplied notebook/results. They are not individual-image
accuracy, clinical sensitivity, or a guarantee for new uploads. The app's model-selection rule
uses validation only and does not alter the original frozen comparison.

## Privacy and files

Upload only public, de-identified research images. Uploaded images and outputs are held in
Streamlit session memory and are not deliberately written to disk, included in global caches,
or used for training by this code. Hosting providers have separate policies. Clear session
removes the app's session references; it is not a guarantee of forensic erasure from server RAM.
No patient data, dataset images, credentials or original notebook outputs are included here.

## Checks

```sh
python -m unittest discover -s tests -v
python verify_model.py --assets model_assets --probes private_verification/validation_probes.npz
```

The first command checks image handling, preprocessing and checkpoint integrity. The second
requires the exported trained weights and private validation probes. It must pass in the target
environment before claiming deployment parity. Dependency pins here describe a candidate
deployment environment, not a claim that the original Colab training used those exact versions.
The export records Colab's environment separately; record `pip freeze` after deployment testing.

See `VALIDATION.md` for checks actually completed locally, `MODEL_CARD.md` for limitations,
`ATTRIBUTION.md` for sources and `CONTRIBUTIONS_AND_AI.md` for disclosure guidance.
