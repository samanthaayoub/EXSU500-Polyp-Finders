# Verification record — December 8, 2026

## Completed locally

- Inspected the supplied 61-cell Colab notebook, including the actual dataset class, model
  definition, training configuration, checkpoint format, frozen-protocol structure and Grad-CAM.
- Left the supplied notebook and all synced source material unchanged.
- All 13 image-handling and model-integrity unit tests passed.
- All authored Python modules passed syntax parsing.
- Compared app preprocessing against the **actual extracted PolypDataset class from the supplied
  notebook** on a varied non-square image. Arrays matched exactly. A minimal tensor wrapper was
  used for this preprocessing-only check; no trained inference was simulated.

## Not completed locally

At initial preparation, the trained checkpoint files were not attached. The subsequent model bundle
has now been received and verified as described below. This local environment
lacks torch, torchvision, segmentation_models_pytorch and Streamlit. No full ML dependency
installation was attempted. Consequently, actual inference, Grad-CAM execution, browser rendering,
performance, hosting resource usage and deployment were **not verified here**.

## Received model bundle — December 8, 2026

- Verified ZIP integrity and the SHA-256 of its 57,416,191-byte tensor-only weight file against both
  model metadata and the attached Colab verification report.
- Seed 44, epoch 27, validation Dice 0.9024300563. Selection used validation, not test results.
- Attached report: all three validation probes have maximum probability difference 0,
  mask agreement 1.0 and Grad-CAM prediction difference 0. Report status: passed.
- These are checks **reported by the executed Colab utility**, not an independent local rerun.
  The private validation image probes were not included in the received bundle.
- Recorded export runtime: PyTorch 2.14.1+cpu and segmentation_models_pytorch 0.5.0.
  Candidate deployment pins now use PyTorch 2.14.1 / torchvision 0.29.1 to match the export's
  PyTorch version. The other runtime dependencies still need target-environment verification.
- Metadata and the numerical Colab report are included in the publishing files. Weights are
  installed locally but omitted from the GitHub source ZIP; use a separate Release asset.

## Next verification steps

1. Run the export notebook in Colab. It verifies frozen checksums, exports tensor-only weights,
   and checks prediction parity on three deterministic validation images. The comparison checks
   CPU app outputs against the notebook-equivalent model and verifies that Grad-CAM does not
   change probabilities. Thresholds for numerical parity are recorded in the report.
2. Repeat `verify_model.py` in the pinned deployment environment using the private probes.
   The Colab check alone does not validate a different deployment environment.
3. Test the actual Streamlit interface with supported and invalid inputs, downloads, upload
   changes, Clear session, concurrent visitors and mobile layout. Inspect the fixed prototype notice.
4. Confirm public, signed-out access to the live URL, and availability through the course deadline
   and required retention period. No public deployment has been performed by preparing these files.

This document intentionally distinguishes implemented features from demonstrated runtime behaviour.

## Interactive interface update — December 9, 2026

Added a scrolling welcome page, image preview, view tabs, overlay opacity and boundary
controls, on-demand Grad-CAM, and explanation downloads. Inference and preprocessing
modules, weights, and the fixed prediction threshold are unchanged.

All 13 existing tests passed. A mocked interface-flow check verified initial state, analysis,
opacity changes without rerunning inference or changing masks, on-demand explanation,
explanation reuse, clearing stale results on new uploads, and clearing the session.
These checks do not validate actual Streamlit browser rendering or trained inference.
Live Colab and public hosting verification remain outstanding.
