# Run and deploy the interface

## 1. Export the actual model first

Use the accompanying Colab export notebook. Its expected selection is seed 44, epoch 27,
based on validation Dice 0.902430. The selection is recomputed from the verified checkpoint
headers without consulting test results. Download the two-file `model_bundle.zip`.

The full verification folder stays private in Drive under
`EXSU500_Kvasir/interface_export/private_verification/`. It contains three validation images
and reference probabilities for parity testing, not training or new test evaluation.

## 2. Run locally (optional)

Use Python 3.11 or 3.12 in a fresh environment. From this folder:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify_model.py --assets model_assets --probes private_verification/validation_probes.npz
python -m streamlit run app.py
```

Copy the private probes from Drive for the parity command; do not commit them. The app uses
CPU by default, including on Mac. No local GPU is required. Download buttons return 352 × 352
outputs. Test with a permitted research image and confirm all panels, probabilities and downloads.

## 3. GitHub and public hosting

Keep this folder as `interface/` inside the complete project repository. Preserve all actual
training/evaluation code, documentation and contributor history elsewhere in that repository.
For an interface-only repository, this folder can instead be its root.

1. Commit the interface source and `model_assets/model_metadata.json` under your own account.
   Do **not** commit `unet_weights.pt`, probes, data, secrets or the ZIP bundles.
2. Add `unet_weights.pt` as an asset to a GitHub Release on the public repository. Copy its direct
   download link (typically `https://github.com/OWNER/REPO/releases/download/TAG/unet_weights.pt`).
   This is a separate weight asset, not the dataset. The metadata contains its expected SHA-256.
3. Sign in to Streamlit Community Cloud, connect the GitHub repository, select the branch and
   `interface/app.py` (or `app.py` if this folder is the repository root), and choose Python 3.11.
4. In app secrets set:

```toml
MODEL_WEIGHTS_URL = "YOUR_ACTUAL_HTTPS_RELEASE_ASSET_URL"
```

5. If deploying as `interface/`, copy `.streamlit/config.toml` to the **repository root's**
   `.streamlit/config.toml`; Streamlit reads its configuration relative to the working directory.
   Keep `requirements.txt` beside `app.py`. Check the dependency-install build log.
6. Set the app to public. Test the direct URL in a signed-out/private browser. Confirm a new
   visitor can upload and obtain a real prediction without signing in. Do not publish a claim
   of successful deployment until this test passes.

Streamlit documents Community Cloud as free. Resource limits and sleeping behaviour apply;
do not assume an uptime guarantee. No account was created, purchase made, or deployment
performed while preparing these files. Check the actual plan and resource limits at deployment.

Official instructions:
- https://docs.streamlit.io/deploy/streamlit-community-cloud
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
- https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/app-settings

## 4. Before submitting the public URL

- Verify the real model's parity report in the pinned deployment environment.
- Check a valid research image, no image, a grayscale mask, a corrupt file and an oversized file.
- Check that changing the upload removes old results and that Clear session clears them.
- Confirm Grad-CAM, the uncalibrated probability label and the prototype notice are visible.
- Download and open the mask, overlay and JSON. Confirm labels and 352 × 352 dimensions.
- Test narrow/mobile layout and a second independent browser session.
- Put the final public URL in the project README and manuscript/video as appropriate.
- Meet the course's requirement to keep the app reachable through May 1, 2027. Check cold-start
  behaviour and availability manually; a temporary Colab share link is not a durable deployment.

The interface bonus is conditional on the course requirements. A source ZIP or GitHub repository
alone is not a live interface. The public-code bonus also requires the **complete project**, not
only this interface component.
