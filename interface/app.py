"""EXSU500 educational segmentation interface. Run with streamlit run app.py."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import streamlit as st
from image_utils import decode_upload, png_bytes, heat_colours
from inference import Segmenter

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("MODEL_ASSET_DIR", str(ROOT / "model_assets")))
st.set_page_config(page_title="Polyp Explorer | EXSU500", page_icon="🔬", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1200px;padding-top:2rem;padding-bottom:7rem;}
.prototype-notice {position:fixed;bottom:0;left:0;width:100%;z-index:999;background:#fff3dd;
 border-top:1px solid #b97a16;padding:12px 18px;color:#49300c;
 font-size:14px;box-shadow:0 2px 8px #00000009;}
.eyebrow {color:#087f73;font-size:12px;letter-spacing:0.14em;font-weight:700;}
.subtitle {color:#506064;font-size:18px;max-width:750px;}
div[data-testid="stMetric"] {border:1px solid #d9e5e2;border-radius:12px;padding:16px;}
</style>
<div class="prototype-notice"><strong>Educational prototype</strong> · Research and educational purposes only.
Not a medical device. Not for clinical use.</div>
<div class="eyebrow">EXSU500 · AI IN MEDICINE</div>
""", unsafe_allow_html=True)
st.title("Polyp Explorer")
st.markdown('<p class="subtitle">Explore a trained model’s segmentation and explanation on a colonoscopy image.</p>', unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model():
    try:
        url = st.secrets.get("MODEL_WEIGHTS_URL", "")
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        url = ""
    return Segmenter(ASSETS, os.environ.get("MODEL_WEIGHTS_URL", url))

with st.sidebar:
    st.subheader("About this prototype")
    st.write("A U-Net with a ResNet-18 encoder, trained on Kvasir-SEG.")
    st.caption("ImageNet initialization · 352 × 352 input · fixed 0.5 threshold")
    st.divider()
    st.markdown("**Study results — five U-Net seeds**")
    st.metric("Mean test Dice", "0.8527")
    st.caption("95% group-bootstrap interval: 0.8228–0.8803. 150 held-out images. These are study averages, not a score for your upload or this single checkpoint.")
    st.markdown("**Known limits**")
    st.write("Errors include missed regions and false regions. Normal colonoscopy frames and external clinical datasets were not evaluated. The app cannot verify that an upload is a colonoscopy image.")
    st.caption("Model probabilities are uncalibrated. A high value does not establish correctness or clinical safety.")

with st.expander("How to use this app and how uploads are handled"):
    st.write("Upload a public, de-identified research JPEG or PNG, then select Segment image. Do not upload identifiable patient images. All result panels and downloaded masks use the model's 352 × 352 resolution; images are resized to a square as in the study.")
    st.write("Uploads are sent to the app server and processed in session memory. This code does not deliberately save uploads to disk or use them for training. The hosting provider's own processing and logging policies also apply. Clear the session when finished.")
    st.write("An empty mask means that no pixels crossed the fixed threshold; it does not establish that no polyp is present. Dice cannot be measured for a new image without a reference annotation.")

uploaded = st.file_uploader("Choose a research colonoscopy image", type=["jpg", "jpeg", "png"], key="upload", help="Colour JPEG or PNG · up to 10 MB · up to 20 megapixels")
data = uploaded.getvalue() if uploaded else None
digest = hashlib.sha256(data).hexdigest() if data else None
if st.session_state.get("input_digest") != digest:
    st.session_state.pop("prediction", None)
    st.session_state.pop("model_info", None)
    st.session_state["input_digest"] = digest

image = None
if data:
    try:
        image = decode_upload(data)
    except ValueError as error:
        st.error(str(error))
        st.session_state.pop("prediction", None)

left, right = st.columns([2, 1])
with left:
    run = st.button("Segment image", type="primary", disabled=image is None)
with right:
    def clear_session():
        for key in ["upload", "prediction", "input_digest", "model_info"]:
            st.session_state.pop(key, None)
    st.button("Clear session", on_click=clear_session)

if not (ASSETS / "model_metadata.json").exists():
    st.info("The interface is ready for setup. The team must add its exported trained-model bundle before predictions are available.")

if run and image is not None:
    st.session_state.pop("prediction", None)
    st.session_state.pop("model_info", None)
    try:
        with st.spinner("Creating the mask and explanation…"):
            engine = load_model()
            result = engine.predict(image, explain=True)
            st.session_state["prediction"] = result
            st.session_state["model_info"] = engine.meta
    except FileNotFoundError:
        st.error("The trained model is not installed. The team needs to complete the model export and deployment setup.")
    except Exception:
        # Do not expose server paths, uploaded contents or credentials to visitors.
        st.error("This image could not be processed. Try another supported image. If this repeats, the team should check the model bundle and deployment verification.")

result = st.session_state.get("prediction")
if result is not None:
    meta = st.session_state["model_info"]
    st.caption(f"Saved U-Net seed {meta['seed']} · checkpoint epoch {meta['epoch']} · selected by validation Dice, not test performance")
    a, b = st.columns(2)
    a.metric("Predicted mask area", f"{100 * result['foreground_fraction']:.1f}% of image")
    mean_prob = result["foreground_mean_probability"]
    b.metric("Mean foreground probability", "Not applicable" if mean_prob is None else f"{mean_prob:.3f}")
    st.caption("Uncalibrated probability averaged only over predicted foreground pixels. This is not the probability that the segmentation is correct, and it is not diagnostic confidence.")
    if not result["mask"].any():
        st.warning("No foreground pixels crossed the threshold. This does not rule out a polyp.")

    cols = st.columns(3)
    for col, title, array in zip(cols, ["Model input", "Predicted mask", "Mask overlay"],
                                  [result["rgb"], result["mask"].astype(np.uint8) * 255, result["overlay"]]):
        with col:
            st.markdown(f"**{title}**")
            st.image(array, use_container_width=True)
    st.caption("White = predicted foreground. Teal overlay and white contour mark the predicted region. All panels: 352 × 352 pixels.")

    st.subheader("Explore the explanation")
    a, b = st.columns([1, 1])
    with a:
        st.image(result["cam_overlay"], caption="Grad-CAM overlay", use_container_width=True)
        ramp = np.tile(np.linspace(0, 1, 352), (16, 1))
        st.image(heat_colours(ramp), use_container_width=True)
        st.caption("0 · lower relative intensity                              1 · higher relative intensity")
    with b:
        st.write("Grad-CAM is a coarse visualization of regions associated with a selected model output. It is not a confidence map or a reference annotation.")
        st.write("Each heatmap is normalized independently. Do not compare its brightness with other images or interpret it as a precise boundary.")
        st.caption(f"Explanation target: {result['target_description']}. Layer: final encoder stage (layer4).")
        if not result["cam_has_contrast"]:
            st.info("The explanation has no spatial contrast; the original image is shown without a heatmap.")

    report = {
        "purpose": "Educational prototype; not a medical device; not for clinical use",
        "seed": meta["seed"], "epoch": meta["epoch"],
        "weights_sha256": meta["weights_sha256"], "resolution": [352, 352],
        "threshold": 0.5, "predicted_mask_fraction": result["foreground_fraction"],
        "uncalibrated_mean_foreground_probability": mean_prob,
        "probability_is_not_correctness_confidence": True,
        "gradcam_target": result["target_description"],
    }
    a, b, c = st.columns(3)
    a.download_button("Download mask", png_bytes(result["mask"].astype(np.uint8) * 255), "predicted_mask_352.png", "image/png")
    b.download_button("Download overlay", png_bytes(result["overlay"]), "mask_overlay_352.png", "image/png")
    c.download_button("Download result details", json.dumps(report, indent=2), "prediction_details.json", "application/json")
else:
    st.markdown("### From image to explanation")
    a, b, c = st.columns(3)
    a.markdown("**01 · Upload**\n\nChoose a public, de-identified research image.")
    b.markdown("**02 · Segment**\n\nInspect the mask and its boundaries on the image.")
    c.markdown("**03 · Review**\n\nExplore the explanation and acknowledge possible errors.")

st.divider()
st.caption("EXSU500 team project · AI-assisted implementation; team review and verification required. Dataset: Kvasir-SEG (Jha et al.). U-Net: Ronneberger et al. Implementation: segmentation_models_pytorch. Grad-CAM: Selvaraju et al.; segmentation-target adaptation follows Jacob Gildenblat's tutorial. See ATTRIBUTION.md for sources.")
