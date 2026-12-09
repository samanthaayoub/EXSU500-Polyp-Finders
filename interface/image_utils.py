"""Image handling shared by the app and its tests; no ML dependencies."""
from io import BytesIO
import warnings
import numpy as np
from PIL import Image, UnidentifiedImageError

SIZE = 352
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def decode_upload(data):
    if not data:
        raise ValueError("Choose a JPEG or PNG image first.")
    if len(data) > MAX_BYTES:
        raise ValueError("Please use an image smaller than 10 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise ValueError("Only JPEG and PNG images are supported.")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Please use a single still image, not an animation.")
                if image.mode not in {"RGB", "RGBA"}:
                    raise ValueError("Please upload a colour image, not a grayscale mask.")
                if min(image.size) < 32 or image.width * image.height > MAX_PIXELS:
                    raise ValueError("Use an image at least 32 pixels wide and high, and at most 20 megapixels.")
                image.load()
                if image.mode == "RGBA" and image.getextrema()[3] != (255, 255):
                    raise ValueError("Transparent images are unsupported. Use the original colour image.")
                # Same orientation behaviour as the notebook: no EXIF transpose.
                return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as error:
        raise ValueError("This file could not be read as a supported image. Try another JPEG or PNG.") from error


def preprocess(image):
    rgb = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    normalized = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return rgb, normalized.transpose(2, 0, 1).copy()


def mask_overlay(rgb, mask):
    result = rgb.astype(np.float32).copy()
    result[mask] = result[mask] * 0.55 + np.array([0, 174, 149]) * 0.45
    # White inner contour, with an explicit background outside the image.
    padded = np.pad(mask, 1, constant_values=False)
    interior = mask.copy()
    for dy, dx in [(0, 1), (2, 1), (1, 0), (1, 2)]:
        interior &= padded[dy:dy + SIZE, dx:dx + SIZE]
    result[mask & ~interior] = [255, 255, 255]
    return result.clip(0, 255).astype(np.uint8)


def heat_colours(values):
    # Fixed perceptual sequential palette: dark purple -> orange -> pale yellow.
    anchors = np.array([[13, 8, 40], [92, 20, 110], [190, 55, 83],
                        [245, 135, 48], [252, 250, 164]], dtype=float)
    return np.stack([np.interp(values, np.linspace(0, 1, len(anchors)), anchors[:, c])
                     for c in range(3)], axis=-1).astype(np.uint8)


def heat_overlay(rgb, cam):
    return (0.45 * rgb + 0.55 * heat_colours(cam)).clip(0, 255).astype(np.uint8)


def png_bytes(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()
