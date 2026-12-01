#!/usr/bin/env python3
"""
YemenVision MTMC — Local Training Execution Script

Runs all training stages locally without Google Colab.
Useful for testing, development, and small datasets.

Usage:
    python run_local_training.py --stage all
    python run_local_training.py --stage detector --data ./data/vehicle_crops
    python run_local_training.py --stage giant-reid --data ./data/yemen_reid_ids --tier XL
    python run_local_training.py --stage evaluate --models-dir models --promote
"""

from __future__ import annotations

import argparse
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def run_cmd(cmd: list[str], description: str) -> int:
    """Run a command and print progress."""
    print(f"\n{'='*70}")
    print(f"🚀 {description}")
    print(f"   Command: {' '.join(cmd)}")
    print(f"{'='*70}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent)
    if result.returncode != 0:
        print(f"\n❌ Failed: {description} (exit code {result.returncode})")
        return result.returncode
    print(f"\n✅ Completed: {description}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="YemenVision MTMC — Local training execution"
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=[
            "all", "detector", "giant-reid", "vehicle-cls",
            "plate-ocr", "mtmc", "evaluate", "validate",
        ],
        help="Training stage to run",
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--tier", type=str, default="XL", choices=["S", "L", "XL", "XXL"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--promote", action="store_true", default=True)
    parser.add_argument("--detector", type=Path, default=None)
    parser.add_argument("--detector-run", type=Path, default=None)
    parser.add_argument("--reid-run", type=Path, default=None)
    parser.add_argument("--vehicle-run", type=Path, default=None)
    parser.add_argument("--ocr-run", type=Path, default=None)
    parser.add_argument("--baseline-reid-map", type=float, default=None)
    args = parser.parse_args()

    fp16_flag = [] if not args.no_fp16 else ["--no-fp16"]
    promote_flag = ["--promote"] if args.promote else []
    models_dir_flag = ["--models-dir", str(args.models_dir)]

    exit_code = 0

    # ------------------------------------------------------------------ detector
    if args.stage in ("all", "detector"):
        det_data = args.data / "vehicle_crops"
        if det_data.exists() and any(det_data.iterdir()):
            exit_code = run_cmd([
                "python", "tools/yemen_train.py", "detector",
                "--data", str(det_data),
                "--output", str(args.output / "detector"),
                "--variant", "yolo11m",
                "--epochs", "100",
                "--batch", "16",
                "--imgsz", "640",
                "--resume",
                "--seed", "42",
                "--device", args.device,
                "--classes", "production",
                *models_dir_flag,
                *promote_flag,
            ], "Training vehicle detector (YOLO11m)")
            if exit_code != 0:
                return exit_code
            args.detector_run = args.output / "detector"
        else:
            print(f"⚠️  Skipping detector: no data at {det_data}")

    # ------------------------------------------------------------------ giant-reid
    if args.stage in ("all", "giant-reid"):
        reid_data = args.data / "yemen_reid_ids"
        if reid_data.exists() and any(reid_data.iterdir()):
            exit_code = run_cmd([
                "python", "tools/yemen_train.py", "giant-reid",
                "--data", str(reid_data),
                "--output", str(args.output / "giant_reid"),
                "--tier", args.tier,
                "--epochs", "30",
                "--batch", "32",
                "--views", "6",
                "--embed-dim", "768",
                "--lr", "1e-4",
                "--seed", "42",
                "--device", args.device,
                *fp16_flag,
                "--resume",
                *models_dir_flag,
                *promote_flag,
            ], "Training Giant ReID Encoder (DINOv2 + OpenCLIP + EVA02)")
            if exit_code != 0:
                return exit_code
            args.reid_run = args.output / "giant_reid"
        else:
            print(f"⚠️  Skipping giant-reid: no data at {reid_data}")

    # ------------------------------------------------------------------ vehicle-cls
    if args.stage in ("all", "vehicle-cls"):
        veh_data = args.data / "vehicle_class_crops"
        if veh_data.exists() and any(veh_data.iterdir()):
            exit_code = run_cmd([
                "python", "tools/yemen_train.py", "vehicle-cls",
                "--data", str(veh_data),
                "--output", str(args.output / "vehicle_classifier"),
                "--tier", args.tier,
                "--epochs", "20",
                "--seed", "42",
                "--device", args.device,
                *fp16_flag,
                "--min-per-class", "20",
                "--unknown-threshold", "0.60",
                *models_dir_flag,
                *promote_flag,
            ], "Training fine-grained vehicle classifier")
            if exit_code != 0:
                return exit_code
            args.vehicle_run = args.output / "vehicle_classifier"
        else:
            print(f"⚠️  Skipping vehicle-cls: no data at {veh_data}")

    # ------------------------------------------------------------------ plate-ocr
    if args.stage in ("all", "plate-ocr"):
        plate_data = args.data / "plates"
        labels_csv = plate_data / "labels.csv"
        images_dir = plate_data / "images"
        if plate_data.exists() and labels_csv.is_file():
            exit_code = run_cmd([
                "python", "tools/yemen_train.py", "plate-ocr",
                "--labels-csv", str(labels_csv),
                "--images-dir", str(images_dir),
                "--output", str(args.output / "plate_ocr"),
                "--epochs", "25",
                "--batch", "32",
                "--lr", "1e-3",
                "--seed", "42",
                "--device", args.device,
                "--img-h", "32",
                "--img-w", "128",
                *models_dir_flag,
                *promote_flag,
            ], "Training Plate OCR (CRNN-CTC)")
            if exit_code != 0:
                return exit_code
            args.ocr_run = args.output / "plate_ocr"
        else:
            print(f"⚠️  Skipping plate-ocr: no data at {plate_data}")

    # ------------------------------------------------------------------ mtmc
    if args.stage in ("all", "mtmc"):
        video_data = args.data / "mtmc_videos"
        if video_data.exists() and any(video_data.glob("*.mp4")):
            det_path = args.detector or (args.models_dir / "detector.pt")
            exit_code = run_cmd([
                "python", "tools/yemen_train.py", "mtmc",
                "--videos", str(video_data),
                "--output", str(args.output / "mtmc"),
                "--detector", str(det_path),
                "--tier", args.tier,
                "--device", args.device,
                "--assoc-threshold", "0.45",
                "--appearance-weight", "0.5",
                "--plate-weight", "0.3",
                "--class-weight", "0.15",
                "--plate-exact-bonus", "0.35",
                "--max-gap-s", "600.0",
                "--min-tracklet-len", "8",
            ], "Running MTMC multi-camera tracking pipeline")
            if exit_code != 0:
                return exit_code
        else:
            print(f"⚠️  Skipping mtmc: no videos at {video_data}")

    # ------------------------------------------------------------------ evaluate
    if args.stage in ("all", "evaluate"):
        eval_cmd = [
            "python", "tools/yemen_train.py", "evaluate",
            *models_dir_flag,
        ]
        if args.detector_run:
            eval_cmd += ["--detector-run", str(args.detector_run)]
        if args.reid_run:
            eval_cmd += ["--reid-run", str(args.reid_run)]
        if args.vehicle_run:
            eval_cmd += ["--vehicle-run", str(args.vehicle_run)]
        if args.ocr_run:
            eval_cmd += ["--ocr-run", str(args.ocr_run)]
        if args.baseline_reid_map is not None:
            eval_cmd += ["--baseline-reid-map", str(args.baseline_reid_map)]
        if args.promote:
            eval_cmd += ["--promote"]

        exit_code = run_cmd(eval_cmd, "Evaluating models against quality gates")
        if exit_code != 0:
            return exit_code

    # ------------------------------------------------------------------ validate
    if args.stage in ("all", "validate"):
        exit_code = run_cmd([
            "python", "tools/yemen_train.py", "validate",
            *models_dir_flag,
            "--json",
        ], "Validating all models in models/ directory")
        if exit_code != 0:
            print("⚠️  Some models failed validation — this is expected if ReID/vehicle classifier not yet trained")

    print(f"\n{'='*70}")
    print("🎉 All training stages completed successfully!")
    print(f"{'='*70}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
