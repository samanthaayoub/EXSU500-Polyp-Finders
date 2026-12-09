"""Frozen U-Net inference. No training, thresholds or checkpoint selection in the UI."""
import hashlib
import json
import os
from pathlib import Path
import threading
import urllib.request
import numpy as np
from image_utils import preprocess, mask_overlay, heat_overlay


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_metadata(path):
    meta = json.loads(Path(path).read_text())
    required = {
        "schema_version": 1, "architecture": "Unet", "encoder": "resnet18",
        "image_size": 352, "threshold": 0.5,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
    }
    for key, value in required.items():
        if meta.get(key) != value:
            raise ValueError(f"Unsupported model metadata field: {key}")
    digest = meta.get("weights_sha256", "")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Missing or invalid checkpoint checksum.")
    return meta


def resolve_weights(meta, asset_dir, download_url=""):
    asset_dir = Path(asset_dir)
    path = asset_dir / "unet_weights.pt"
    if not path.exists():
        if not download_url:
            raise FileNotFoundError("The trained model has not been installed yet.")
        if not download_url.startswith("https://"):
            raise ValueError("The model download must use HTTPS.")
        asset_dir.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        try:
            request = urllib.request.Request(download_url, headers={"User-Agent": "EXSU500-PolypExplorer/1"})
            with urllib.request.urlopen(request, timeout=60) as response, open(temporary, "wb") as file:
                if not response.geturl().startswith("https://"):
                    raise ValueError("Model download redirected away from HTTPS.")
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 150 * 1024 * 1024:
                        raise ValueError("Model download exceeded the expected size limit.")
                    file.write(chunk)
            if sha256_file(temporary) != meta["weights_sha256"]:
                raise ValueError("Downloaded model checksum does not match its metadata.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256_file(path) != meta["weights_sha256"]:
        raise ValueError("Model checksum does not match its metadata.")
    return path


class Segmenter:
    def __init__(self, asset_dir, download_url="", device="cpu"):
        import torch
        import segmentation_models_pytorch as smp
        self.torch = torch
        self.meta = read_metadata(Path(asset_dir) / "model_metadata.json")
        weights = resolve_weights(self.meta, asset_dir, download_url)
        self.device = torch.device(device)
        if device == "cpu":
            torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
        self.model = smp.Unet(encoder_name="resnet18", encoder_weights=None,
                              in_channels=3, classes=1, activation=None)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        # A shared model must not run Grad-CAM hooks concurrently across visitors.
        self.lock = threading.Lock()

    def predict(self, image, explain=True):
        torch = self.torch
        rgb, array = preprocess(image)
        x = torch.from_numpy(array).unsqueeze(0).to(self.device)
        cam = None
        target_description = None
        with self.lock:
            if explain:
                captured = {}
                def hook(module, inputs, output):
                    captured["activation"] = output
                handle = self.model.encoder.layer4.register_forward_hook(hook)
                try:
                    with torch.enable_grad():
                        x.requires_grad_(True)
                        logits = self.model(x)
                        region = (logits.detach().sigmoid() >= 0.5).to(logits.dtype)
                        target_description = "Mean logit over predicted foreground"
                        if not region.any().item():
                            region = torch.zeros_like(logits)
                            region.reshape(-1)[logits.detach().argmax().item()] = 1
                            target_description = "Highest-logit pixel; prediction was empty"
                        target = (logits * region).sum() / region.sum()
                        activation = captured["activation"]
                        gradient = torch.autograd.grad(target, activation)[0]
                        weights = gradient.mean((2, 3), keepdim=True)
                        heat = torch.relu((weights * activation).sum(1, keepdim=True))
                        heat = torch.nn.functional.interpolate(
                            heat, size=(352, 352), mode="bilinear", align_corners=False)
                        cam = heat[0, 0].detach().cpu().numpy()
                finally:
                    handle.remove()
            else:
                with torch.inference_mode():
                    logits = self.model(x)
            probabilities = logits.detach().sigmoid()[0, 0].cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise ValueError("The model produced invalid values. No prediction is displayed.")
        mask = probabilities >= 0.5
        cam_has_contrast = cam is not None and float(np.ptp(cam)) > 1e-12
        if cam is not None:
            if not np.isfinite(cam).all():
                raise ValueError("The explanation produced invalid values.")
            cam = (cam - cam.min()) / np.ptp(cam) if cam_has_contrast else np.zeros_like(cam)
        return {
            "rgb": rgb, "mask": mask, "probabilities": probabilities,
            "overlay": mask_overlay(rgb, mask), "cam": cam,
            "cam_overlay": heat_overlay(rgb, cam) if cam_has_contrast else rgb.copy(),
            "cam_has_contrast": cam_has_contrast,
            "target_description": target_description,
            "foreground_fraction": float(mask.mean()),
            "foreground_mean_probability": float(probabilities[mask].mean()) if mask.any() else None,
        }
