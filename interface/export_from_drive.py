"""Run in Colab after mounting Drive. Exports saved weights; never trains."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np
from PIL import Image
from inference import sha256_file


def export(project, destination):
    import torch
    import segmentation_models_pytorch as smp
    import pandas as pd
    protocol_path = project / "final_evaluation" / "frozen_protocol.json"
    protocol = json.loads(protocol_path.read_text())

    def verify(path):
        if protocol["files_sha256"].get(str(path)) != sha256_file(path):
            raise ValueError(f"Frozen-file verification failed: {path}")

    # Select using validation alone. Read all five verified checkpoint headers.
    candidates = []
    for seed in [11, 22, 33, 44, 55]:
        folder = project / "checkpoints" / f"unet_full_v1_seed{seed}"
        weights = folder / "best.pt"
        config_path = folder / "config.json"
        verify(weights)
        verify(config_path)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        config = json.loads(config_path.read_text())
        if checkpoint["config"] != config or config["seed"] != seed:
            raise ValueError("Checkpoint configuration differs from frozen configuration.")
        candidates.append({"seed": seed, "validation_dice": float(checkpoint["validation_dice"]),
                           "epoch": int(checkpoint["epoch"]), "path": str(weights)})
        del checkpoint
    winner = sorted(candidates, key=lambda row: (-row["validation_dice"], row["seed"]))[0]
    path = Path(winner["path"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["encoder"] != "resnet18" or config["image_size"] != 352 or config["threshold"] != 0.5:
        raise ValueError("This interface expects the notebook's fixed ResNet-18 U-Net configuration.")

    assets = destination / "model_assets"
    assets.mkdir(parents=True, exist_ok=True)
    private = destination / "private_verification"
    private.mkdir(parents=True, exist_ok=True)
    exported_weights = assets / "unet_weights.pt"
    # Keep only tensors, without optimizer state or private Drive paths.
    torch.save({key: value.detach().cpu() for key, value in checkpoint["model_state_dict"].items()}, exported_weights)
    metadata = {
        "schema_version": 1, "architecture": "Unet", "encoder": "resnet18",
        "image_size": 352, "threshold": 0.5,
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "seed": winner["seed"], "epoch": winner["epoch"],
        "validation_dice": winner["validation_dice"],
        "selection": "Highest saved validation Dice across five seeds; smallest seed breaks ties. No test scores used.",
        "all_validation_candidates": [{k: v for k, v in row.items() if k != "path"} for row in candidates],
        "source_checkpoint_sha256": sha256_file(path),
        "frozen_protocol_sha256": sha256_file(protocol_path),
        "weights_sha256": sha256_file(exported_weights),
        "smp_version": smp.__version__, "torch_export_version": torch.__version__,
    }
    (assets / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    split_path = project / "splits" / "grouped_split.csv"
    verify(split_path)
    split = pd.read_csv(split_path)
    validation_ids = sorted(split.loc[split["split"] == "validation", "image_id"].tolist())
    if len(validation_ids) != 150 or set(validation_ids) != set(config["validation_ids"]):
        raise ValueError("Validation IDs do not match the frozen training configuration.")
    probe_ids = validation_ids[:3]  # Deterministic, not selected for good scores.
    data_root = Path("/content/kvasir_data")
    roots = [p for p in data_root.rglob("images") if p.is_dir()
             and not any(part.startswith(".") or part == "__MACOSX" for part in p.parts)
             and (p.parent / "masks").is_dir()]

    def read_image(image_id):
        matches = [p for root in roots for p in root.iterdir()
                   if p.stem == image_id and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if len(matches) == 1:
            return matches[0].read_bytes()
        archive = project / "kvasir-seg.zip"
        with zipfile.ZipFile(archive) as zipped:
            names = [name for name in zipped.namelist()
                     if Path(name).stem == image_id and Path(name).parent.name == "images"
                     and not any(part.startswith(".") or part == "__MACOSX" for part in Path(name).parts)]
            if len(names) != 1:
                raise ValueError(f"Cannot uniquely locate validation image {image_id}.")
            return zipped.read(names[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3,
                     classes=1, activation=None).to(device).eval()
    model.load_state_dict(checkpoint["model_state_dict"])
    rgb_images, expected = [], []
    # Independent transcription of PolypDataset's no-augmentation path.
    for image_id in probe_ids:
        with Image.open(BytesIO(read_image(image_id))) as image:
            rgb = np.array(image.convert("RGB").resize((352, 352), Image.Resampling.BILINEAR))
        array = rgb.astype(np.float32) / 255.0
        array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())[None].to(device)
        with torch.inference_mode():
            probabilities = model(tensor).sigmoid()[0, 0].cpu().numpy()
        rgb_images.append(rgb)
        expected.append(probabilities)
    np.savez_compressed(private / "validation_probes.npz", rgb=np.stack(rgb_images),
                        probabilities=np.stack(expected), image_ids=np.array(probe_ids))
    (private / "export_environment.txt").write_text(subprocess.check_output(
        [sys.executable, "-m", "pip", "freeze"], text=True))
    print(f"Exported seed {winner['seed']}, epoch {winner['epoch']}, validation Dice {winner['validation_dice']:.6f}.")
    print("All five source checkpoints verified against the frozen protocol.")
    print("Private validation probes saved for deployment parity checks. Do not publish these dataset images.")
    print("No training, test evaluation, or changes to existing project artifacts performed.")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path("/content/drive/MyDrive/EXSU500_Kvasir"))
    parser.add_argument("--out", type=Path, default=Path("/content/drive/MyDrive/EXSU500_Kvasir/interface_export"))
    args = parser.parse_args()
    export(args.project, args.out)
