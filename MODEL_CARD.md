# Model Card: U-Net (ResNet-18 encoder) for polyp segmentation

> ⚠️ Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.

## Model
- U-Net with an ImageNet-pretrained ResNet-18 encoder (`segmentation-models-pytorch` 0.5.0)
- Input: an RGB colonoscopy image resized to 352×352. Output: a per-pixel polyp probability, thresholded at 0.5.
- Five training runs (seeds 11, 22, 33, 44, 55). Results are reported as the mean across seeds; this is not an ensemble.

## Intended use
Research and teaching: showing how deep segmentation compares with simpler methods on a public dataset. It is not for diagnosis, screening or any decision about a patient.

## Training data
Kvasir-SEG (Simula Research Laboratory), 700 training and 150 validation images. Near-duplicate images were grouped so that no group crosses splits. Augmentation: flips, 90° rotations, and brightness, contrast and saturation changes (±15%).

## Evaluation data
150 held-out Kvasir-SEG test images (30 small, 116 medium and 4 large polyps). The test set was evaluated once, after all models and settings had been frozen.

## Metrics (test set)
- Dice 0.853 ± 0.005 across seeds (95% group-bootstrap CI 0.823–0.880)
- IoU 0.783 ± 0.007
- Precision 0.879, recall 0.879
- HD95 37.6 ± 1.5 pixels (at 352×352)
- For comparison: random forest Dice 0.448, colour-threshold baseline Dice 0.273

## Known limitations
- Trained and tested on one public dataset from a single source. Performance on other hospitals, endoscopes or imaging settings is unknown.
- Every training image contains a polyp. The model was never shown polyp-free frames and may produce false positives on them.
- Failure modes seen in the worst test cases: false regions on non-polyp tissue, under-segmentation of polyps, and empty predictions (1–2 test images per seed).
- Only 4 test images had large polyps, so results for large polyps are uncertain.
- Works on still images only; not evaluated on video.

## Should not be used on
- Real patients or for any clinical decision
- Images from other centres or endoscope systems without separate validation
- Colonoscopy video, or frames that may contain no polyp
- Other imaging types (e.g. capsule endoscopy, CT colonography)
