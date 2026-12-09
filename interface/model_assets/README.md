Place the exported `model_metadata.json` here. It is safe to include this metadata in the repository.

For local testing also place `unet_weights.pt` here. This file is intentionally ignored by Git.
For public deployment host the weights as a GitHub Release asset and set `MODEL_WEIGHTS_URL`
in Streamlit secrets. The app verifies the weights against the SHA-256 in the metadata.

The interface never substitutes random weights if the trained model is missing.
