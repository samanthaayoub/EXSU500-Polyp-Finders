"""Educational polyp segmentation explorer. Run with streamlit run app.py."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import streamlit as st
from image_utils import decode_upload, png_bytes, heat_colours
from inference import Segmenter

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get('MODEL_ASSET_DIR', str(ROOT / 'model_assets')))
st.set_page_config(page_title='Polyp Finder | EXSU500', page_icon='🔬', layout='wide')
st.markdown('''
<style>
html {scroll-behavior:smooth;}
.block-container {max-width:1180px;padding-top:2rem;padding-bottom:8rem;}
.hero {padding: clamp(28px,6vw,72px);border:1px solid #cce4dc;border-radius:28px;
 background:linear-gradient(125deg,#e7f5ee 0%,#f5faf8 65%,#e0efef 100%);margin-bottom:30px;}
.hero h1 {color:#123e36;font-size:clamp(40px,6vw,68px);line-height:1.08;letter-spacing:-.04em;}
.hero p {color:#395a53;font-size:19px;max-width:650px;line-height:1.7;}
.eyebrow {color:#087f73;font-size:12px;letter-spacing:.15em;font-weight:700;}
.hero .cta {display:inline-block;background:#087f73;color:white;padding:13px 24px;
 border-radius:10px;text-decoration:none;font-weight:600;margin-top:14px;}
.step {border-top:2px solid #cce4dc;padding:18px 4px;min-height:130px;}
.step span {color:#087f73;font-weight:700;font-size:13px;}
.step h3 {font-size:20px;color:#17312f;padding:8px 0;}
.step p {color:#50655f;font-size:15px;}
#try-model {scroll-margin-top:80px;}
div[data-testid="stMetric"] {border:1px solid #d9e5e2;border-radius:14px;padding:16px;}
.prototype-notice {position:fixed;bottom:0;left:0;width:100%;box-sizing:border-box;z-index:999;
 background:#fff3dd;border-top:1px solid #b97a16;padding:10px 18px;color:#49300c;font-size:13px;}
</style>
<div class="prototype-notice"><strong>Educational prototype</strong> · Research and educational purposes only.
Not a medical device. Not for clinical use.</div>
<div class="hero">
<div class="eyebrow">EXSU500 · AI IN MEDICINE</div>
<h1>Welcome to<br>Polyp Finder.</h1>
<p>Explore how a trained AI model outlines polyp regions in colonoscopy images.
Upload a research image, inspect its predicted mask, and explore the model’s explanation.</p>
<a class="cta" href="#try-model" target="_self">Try the model ↓</a>
</div>
''', unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model():
    try:
        url = st.secrets.get('MODEL_WEIGHTS_URL', '')
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        url = ''
    return Segmenter(ASSETS, os.environ.get('MODEL_WEIGHTS_URL', url))


def clear_session():
    for key in ('upload', 'prediction', 'input_digest', 'model_info', 'explanation', 'opacity', 'outline'):
        st.session_state.pop(key, None)


with st.sidebar:
    st.subheader('Polyp Finder')
    st.write('Explore • Compare • Explain')
    st.caption('U-Net with a ResNet-18 encoder · Kvasir-SEG')
    st.divider()
    st.markdown('**Study results — five U-Net seeds**')
    st.metric('Mean test Dice', '0.8527')
    st.caption('95% group-bootstrap interval: 0.8228–0.8803. 150 held-out images. Study averages, not a score for your upload or this single checkpoint.')
    st.caption('The deployed checkpoint was selected using validation performance. No training takes place in this app.')

st.subheader('From image to explanation')
for col, number, title, description in zip(st.columns(3), ['01', '02', '03'],
        ['Upload an image', 'Explore the mask', 'Explain the prediction'],
        ['Choose a colour research JPG or PNG.', 'Compare views and adjust the overlay.', 'Generate Grad-CAM to explore the model output.']):
    with col:
        st.markdown(f'<div class="step"><span>{number}</span><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)

st.markdown('<div id="try-model"></div>', unsafe_allow_html=True)
st.header('Try the model')
st.write('Start with a public, de-identified research colonoscopy image.')
with st.expander('Before uploading: image requirements and privacy'):
    st.write('Use a colour JPEG or PNG, up to 10 MB and 20 megapixels. Do not upload identifiable patient images. The app cannot verify that an upload is a colonoscopy image.')
    st.write('Images are sent to the app server and processed in session memory. This code does not deliberately save uploads to disk or use them for training. Hosting-provider processing and logging policies also apply. Select Clear image when finished.')
    st.write('Result panels and downloads use 352 × 352 pixels. The input is resized to a square using the same preprocessing as the study.')

uploaded = st.file_uploader('Choose a research image', type=['jpg', 'jpeg', 'png'], key='upload')
data = uploaded.getvalue() if uploaded else None
digest = hashlib.sha256(data).hexdigest() if data else None
if st.session_state.get('input_digest') != digest:
    for key in ('prediction', 'model_info', 'explanation'):
        st.session_state.pop(key, None)
    st.session_state['input_digest'] = digest
image = None
if data:
    try:
        image = decode_upload(data)
    except ValueError as error:
        st.error(str(error))
        for key in ('prediction', 'model_info', 'explanation'):
            st.session_state.pop(key, None)

if image is not None and st.session_state.get('prediction') is None:
    preview_col, detail_col = st.columns([1, 2])
    preview_col.image(image, caption='Your uploaded image', use_container_width=True)
    detail_col.write('Ready to analyze')
    detail_col.caption(f'{image.width} × {image.height} pixels · RGB image')
    detail_col.write('The model will generate a pixel-level mask. You can then adjust the overlay and request an explanation.')
a, b = st.columns([2, 1])
run = a.button('Analyze image', type='primary', disabled=image is None)
b.button('Clear image', on_click=clear_session)

if run and image is not None:
    for key in ('prediction', 'model_info', 'explanation'):
        st.session_state.pop(key, None)
    try:
        with st.spinner('Loading the trained model and generating your mask…'):
            engine = load_model()
            st.session_state['prediction'] = engine.predict(image, explain=False)
            st.session_state['model_info'] = engine.meta
    except FileNotFoundError:
        st.error('The trained model is not installed. The team needs to complete deployment setup.')
    except Exception:
        st.error('This image could not be processed. Try another supported image. If this repeats, the team should check the model bundle and deployment verification.')

result = st.session_state.get('prediction')
if result is not None:
    meta = st.session_state['model_info']
    st.divider()
    st.header('Explore your result')
    st.caption(f"Saved U-Net seed {meta['seed']} · checkpoint epoch {meta['epoch']} · fixed prediction threshold 0.5")
    a, b = st.columns(2)
    a.metric('Predicted mask area', f"{100 * result['foreground_fraction']:.1f}% of image")
    mean_prob = result['foreground_mean_probability']
    b.metric('Mean foreground probability', 'Not applicable' if mean_prob is None else f'{mean_prob:.3f}')
    st.caption('Uncalibrated probability averaged over predicted foreground pixels. This is not diagnostic confidence or the probability that the segmentation is correct.')
    if not result['mask'].any():
        st.warning('No pixels crossed the threshold. This does not rule out a polyp.')

    opacity = st.slider('Overlay opacity', 0, 100, 45, step=5, key='opacity', help='Changes the display only; it does not change the prediction.')
    outline = st.checkbox('Show predicted boundary', value=True, key='outline')
    rgb, mask = result['rgb'], result['mask']
    overlay = rgb.astype(np.float32).copy()
    alpha = opacity / 100.0
    overlay[mask] = overlay[mask] * (1-alpha) + np.array([0, 174, 149]) * alpha
    if outline:
        padded = np.pad(mask, 1, constant_values=False)
        interior = mask.copy()
        h, w = mask.shape
        for dy, dx in [(0, 1), (2, 1), (1, 0), (1, 2)]:
            interior &= padded[dy:dy+h, dx:dx+w]
        overlay[mask & ~interior] = 255
    overlay = overlay.clip(0, 255).astype(np.uint8)
    compare_tab, original_tab, mask_tab, overlay_tab = st.tabs(['Compare', 'Original', 'Mask', 'Overlay'])
    with compare_tab:
        a, b = st.columns(2)
        a.image(rgb, caption='Original — resized model input', use_container_width=True)
        b.image(overlay, caption='Predicted region over the image', use_container_width=True)
    with original_tab:
        st.image(rgb, caption='Original — resized to 352 × 352', width=600)
    with mask_tab:
        st.image(mask.astype(np.uint8)*255, caption='White = predicted foreground', width=600)
    with overlay_tab:
        st.image(overlay, caption='Teal = predicted region; white = boundary when enabled', width=600)
    st.caption('All result views and downloads are 352 × 352 pixels. Display controls do not change the model or mask.')

    st.subheader('Why did the model predict this?')
    st.write('Explore a Grad-CAM visualization of regions associated with the model output.')
    explanation = st.session_state.get('explanation')
    if explanation is None and st.button('Explain prediction', type='secondary'):
        try:
            with st.spinner('Generating Grad-CAM…'):
                explained = load_model().predict(image, explain=True)
                if not np.array_equal(explained['mask'], mask):
                    raise ValueError('Explanation prediction differed from the displayed mask.')
                st.session_state['explanation'] = explained
                explanation = explained
        except Exception:
            st.error('The explanation could not be generated. Your prediction is still available. Try again or ask the team to check the deployment.')
    if explanation is not None:
        a, b = st.columns(2)
        a.image(explanation['cam_overlay'], caption='Grad-CAM overlay', use_container_width=True)
        with b:
            st.write('Brighter regions indicate higher relative Grad-CAM intensity for the selected output. This is a coarse explanation, not a confidence map or a reference mask.')
            st.write('Each heatmap is normalized independently. Its brightness cannot be compared across images or interpreted as a precise boundary.')
            st.image(heat_colours(np.tile(np.linspace(0, 1, 352), (16, 1))), use_container_width=True)
            st.caption('0 · lower relative intensity → 1 · higher relative intensity')
            st.caption(f"Target: {explanation['target_description']}. Layer: final encoder stage (layer4).")
            if not explanation['cam_has_contrast']:
                st.info('No spatial contrast was found; the original image is shown without a heatmap.')

    st.subheader('Take your results with you')
    report = {
        'purpose': 'Educational prototype; not a medical device; not for clinical use',
        'seed': meta['seed'], 'epoch': meta['epoch'], 'weights_sha256': meta['weights_sha256'],
        'resolution': [352, 352], 'threshold': 0.5,
        'predicted_mask_fraction': result['foreground_fraction'],
        'uncalibrated_mean_foreground_probability': mean_prob,
        'probability_is_not_correctness_confidence': True,
        'overlay_opacity': alpha, 'overlay_boundary_enabled': outline,
        'gradcam_generated': explanation is not None,
        'gradcam_target': explanation['target_description'] if explanation is not None else None,
    }
    a, b, c = st.columns(3)
    a.download_button('Download mask', png_bytes(mask.astype(np.uint8)*255), 'predicted_mask_352.png', 'image/png')
    b.download_button('Download current overlay', png_bytes(overlay), 'mask_overlay_352.png', 'image/png')
    c.download_button('Download result details', json.dumps(report, indent=2), 'prediction_details.json', 'application/json')
    if explanation is not None:
        st.download_button('Download Grad-CAM', png_bytes(explanation['cam_overlay']), 'gradcam_352.png', 'image/png')

st.divider()
st.header('About this project')
a, b = st.columns(2)
with a:
    st.markdown('**An experiment in image segmentation**')
    st.write('This EXSU500 project compares a colour baseline, random forest, and U-Net on Kvasir-SEG. This interface demonstrates one saved U-Net selected using validation performance.')
with b:
    st.markdown('**Understand the limits**')
    st.write('The model can miss regions or mark unrelated tissue. Normal colonoscopy frames and external clinical datasets were not evaluated. Dice for a new upload requires a reference annotation; it cannot be inferred from model probability.')
with st.expander('Study methods and credits'):
    st.write('ImageNet initialization · 352 × 352 input · fixed threshold 0.5. The reported study averages cover five seeds on 150 held-out images; this interface uses seed 44.')
    st.write('Dataset: Kvasir-SEG (Jha et al.). U-Net: Ronneberger et al. Implementation: segmentation_models_pytorch. Grad-CAM: Selvaraju et al.; segmentation-target adaptation follows Jacob Gildenblat’s tutorial. See ATTRIBUTION.md for sources.')
    st.caption('AI-assisted implementation; team review and verification required.')
st.caption('EXSU500 · Polyp Finder · Research and education')
