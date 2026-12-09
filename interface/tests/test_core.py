import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from image_utils import decode_upload, preprocess, mask_overlay, png_bytes, MAX_BYTES
from inference import read_metadata, resolve_weights


def encoded(image, format="PNG"):
    buffer = BytesIO()
    image.save(buffer, format=format)
    return buffer.getvalue()


class ImageContractTests(unittest.TestCase):
    def test_rgb_roundtrip(self):
        image = Image.new("RGB", (60, 40), (120, 80, 30))
        self.assertEqual(decode_upload(encoded(image)).size, (60, 40))

    def test_jpeg_accepted(self):
        image = Image.new("RGB", (64, 48), (120, 80, 30))
        self.assertEqual(decode_upload(encoded(image, "JPEG")).mode, "RGB")

    def test_invalid_and_missing(self):
        for data in [None, b"", b"this is not an image"]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                decode_upload(data)

    def test_size_limit(self):
        with self.assertRaises(ValueError):
            decode_upload(b"a" * (MAX_BYTES + 1))

    def test_masks_and_tiny_images_rejected(self):
        for image in [Image.new("L", (64, 64)), Image.new("RGB", (10, 64))]:
            with self.assertRaises(ValueError):
                decode_upload(encoded(image))

    def test_transparent_rejected(self):
        with self.assertRaises(ValueError):
            decode_upload(encoded(Image.new("RGBA", (64, 64), (0, 0, 0, 0))))

    def test_unsupported_format(self):
        with self.assertRaises(ValueError):
            decode_upload(encoded(Image.new("RGB", (64, 64)), "BMP"))

    def test_preprocessing_matches_notebook(self):
        # Non-square, varied input detects resize/interpolation/channel mistakes.
        array = np.random.default_rng(11).integers(0, 256, (63, 101, 3), dtype=np.uint8)
        image = Image.fromarray(array)
        actual_rgb, actual = preprocess(image)
        notebook_rgb = np.array(image.convert("RGB").resize((352, 352), Image.Resampling.BILINEAR))
        expected = notebook_rgb.astype(np.float32) / 255.0
        expected = (expected - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        np.testing.assert_array_equal(actual_rgb, notebook_rgb)
        np.testing.assert_array_equal(actual, expected.transpose(2, 0, 1))
        self.assertEqual(actual.dtype, np.float32)

    def test_overlay_preserves_background(self):
        rgb = np.full((352, 352, 3), 90, dtype=np.uint8)
        mask = np.zeros((352, 352), dtype=bool)
        mask[30:60, 40:70] = True
        overlay = mask_overlay(rgb, mask)
        np.testing.assert_array_equal(overlay[~mask], rgb[~mask])
        self.assertTrue((overlay[30, 40] == 255).all())

    def test_mask_download_exact(self):
        mask = np.zeros((352, 352), dtype=np.uint8)
        mask[20:50, 50:80] = 255
        np.testing.assert_array_equal(np.array(Image.open(BytesIO(png_bytes(mask)))), mask)


class IntegrityTests(unittest.TestCase):
    def test_hash_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unet_weights.pt"
            path.write_bytes(b"trusted test fixture")
            meta = {"weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertEqual(resolve_weights(meta, directory), path)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                resolve_weights(meta, directory)

    def test_no_random_model_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                resolve_weights({"weights_sha256": "0" * 64}, directory)

    def test_unsupported_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_metadata.json"
            path.write_text(json.dumps({"schema_version": 1, "image_size": 256}))
            with self.assertRaises(ValueError):
                read_metadata(path)


if __name__ == "__main__":
    unittest.main()
