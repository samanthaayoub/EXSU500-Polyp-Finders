"""Check notebook/app prediction parity and Grad-CAM before publication."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from inference import Segmenter


def verify(assets, probes, report_path):
    engine = Segmenter(assets, device="cpu")
    with np.load(probes, allow_pickle=False) as data:
        rows = []
        for rgb, expected, image_id in zip(data["rgb"], data["probabilities"], data["image_ids"]):
            image = Image.fromarray(rgb)
            plain = engine.predict(image, explain=False)
            explained = engine.predict(image, explain=True)
            difference = float(np.max(np.abs(plain["probabilities"] - expected)))
            agreement = float(np.mean(plain["mask"] == (expected >= 0.5)))
            explanation_difference = float(np.max(np.abs(plain["probabilities"] - explained["probabilities"])))
            passed = difference <= 1e-4 and agreement >= 0.9999 and explanation_difference <= 1e-6
            passed = bool(passed and np.isfinite(explained["cam"]).all() and explained["cam"].shape == (352, 352))
            rows.append({"image_id": str(image_id), "max_probability_difference": difference,
                         "mask_agreement": agreement, "gradcam_prediction_difference": explanation_difference,
                         "passed": passed})
    report = {"device": "cpu", "seed": engine.meta["seed"], "weights_sha256": engine.meta["weights_sha256"],
              "tolerances": {"max_probability_difference": 1e-4, "min_mask_agreement": 0.9999,
                             "max_gradcam_prediction_difference": 1e-6},
              "checks": rows, "passed": bool(rows) and all(row["passed"] for row in rows)}
    Path(report_path).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Parity check failed. Investigate preprocessing/environment before deploying; do not tune against test results.")
    print("PASS: exported model reproduces notebook probabilities on three validation images; Grad-CAM leaves predictions unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, default=Path("model_assets"))
    parser.add_argument("--probes", type=Path, default=Path("private_verification/validation_probes.npz"))
    parser.add_argument("--report", type=Path, default=Path("verification_report.json"))
    args = parser.parse_args()
    verify(args.assets, args.probes, args.report)
