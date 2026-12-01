"""Professional vehicle detector training for YemenVision MTMC.

Supports YOLO11n/s/m/l/x with:
- Checkpoint resume (--resume)
- Large dataset streaming (tens of GB)
- 21-class Yemen taxonomy or 9-class production set
- mAP50/mAP50-95/precision/recall evaluation
- Automatic manifest signing on promotion
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(f"ultralytics is required: {exc}")


# Yemen 21-class taxonomy (matches config.json)
YEMEN_21_CLASSES = [
    "ambulance", "army vehicle", "auto rickshaw", "bicycle", "bus", "car",
    "garbagevan", "human hauler", "minibus", "minivan", "motorbike", "pickup",
    "policecar", "rickshaw", "scooter", "suv", "taxi", "three wheelers -CNG-",
    "truck", "van", "wheelbarrow",
]

# Short 9-class production set
PRODUCTION_9_CLASSES = [
    "car", "pickup", "van", "minibus", "bus", "truck",
    "motorcycle", "bicycle", "three_wheeler",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_data_yaml(data_dir: Path, classes: list[str], yaml_path: Path) -> None:
    """Build YOLO data.yaml from class folders."""
    # Expect structure: data_dir/images/train, data_dir/images/val, data_dir/labels/train, data_dir/labels/val
    yaml_content = {
        "path": str(data_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes,
    }
    import yaml
    yaml_path.write_text(yaml.dump(yaml_content, allow_unicode=True, sort_keys=False), encoding="utf-8")


def train_detector(
    data_dir: Path,
    output_dir: Path,
    model_variant: str = "yolo11m",
    epochs: int = 100,
    batch: int = 16,
    imgsz: int = 640,
    resume: bool = False,
    seed: int = 42,
    device: str = "0",
    classes: list[str] | None = None,
    patience: int = 25,
    cache: bool = True,
) -> dict[str, Any]:
    """Train vehicle detector with checkpoint resume support."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    classes = classes or PRODUCTION_9_CLASSES
    yaml_path = run_dir / "data.yaml"
    build_data_yaml(data_dir, classes, yaml_path)

    # Resume logic: find latest checkpoint
    resume_path = None
    if resume:
        for cand in [output_dir / "best.pt", output_dir / "last.pt", run_dir / "weights" / "best.pt", run_dir / "weights" / "last.pt"]:
            if cand.exists():
                resume_path = cand
                break
        if resume_path:
            print(f"🔄 Resuming detector from checkpoint: {resume_path}")

    # Load model
    if resume_path:
        model = YOLO(str(resume_path))
    else:
        model = YOLO(f"{model_variant}.pt")

    print(f"🚀 Training detector: {model_variant}, epochs={epochs}, batch={batch}, imgsz={imgsz}")
    print(f"   Classes: {len(classes)} -> {classes}")
    print(f"   Data: {data_dir}")
    print(f"   Output: {run_dir}")

    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        patience=patience,
        seed=seed,
        device=device,
        project=str(output_dir),
        name=run_id,
        exist_ok=True,
        verbose=True,
        cache=cache,
    )

    # Copy best weights to output_dir/best.pt for easy access
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, output_dir / "best.pt")
        shutil.copy2(best_weights, output_dir / "last.pt")
        print(f"✅ Best weights saved to {output_dir / 'best.pt'}")

    # Validation metrics
    val_metrics = {}
    try:
        val = model.val(data=str(yaml_path), imgsz=imgsz, batch=batch, device=device, verbose=False)
        val_metrics = {
            "map50": float(val.box.map50),
            "map50_95": float(val.box.map),
            "precision": float(val.box.mp),
            "recall": float(val.box.mr),
            "f1": float(val.box.f1) if hasattr(val.box, "f1") else 0.0,
        }
        print(f"📊 Validation: mAP50={val_metrics['map50']:.4f}, mAP50-95={val_metrics['map50_95']:.4f}, "
              f"P={val_metrics['precision']:.4f}, R={val_metrics['recall']:.4f}")
    except Exception as exc:
        print(f"⚠️ Validation metrics unavailable: {exc}")

    # Save run manifest
    manifest = {
        "run_id": run_id,
        "model_variant": model_variant,
        "classes": classes,
        "num_classes": len(classes),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "seed": seed,
        "device": device,
        "best_weights": str(output_dir / "best.pt"),
        "val_metrics": val_metrics,
        "created_at": datetime.now(timezone).isoformat() + "Z",
    }
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return manifest


def promote_detector(weights_path: Path, models_dir: Path, canonical_name: str = "detector.pt") -> dict[str, Any]:
    """Promote trained detector to models/ with manifest signing."""
    from yemenvision.registry import ModelRegistry
    from tools.promote_model import promote

    models_dir.mkdir(parents=True, exist_ok=True)
    registry = ModelRegistry(models_dir, trusted_models_only=True)

    result = promote(
        source=weights_path,
        models_dir=models_dir,
        canonical_name=canonical_name,
        kind="detector",
        origin=str(weights_path),
    )
    print(f"✅ Detector promoted: {canonical_name} (sha256={result['sha256'][:16]}...)")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YemenVision vehicle detector (YOLO11)")
    parser.add_argument("--data", type=Path, required=True, help="Path to dataset root (images/train, images/val, labels/train, labels/val)")
    parser.add_argument("--output", type=Path, default=Path("runs/detector"), help="Output directory")
    parser.add_argument("--variant", type=str, default="yolo11m", choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from latest checkpoint if available")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--classes", type=str, default="production", choices=["production", "yemen21"])
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--no-cache", action="store_true", help="Disable dataset caching")
    parser.add_argument("--promote", action="store_true", help="Promote best weights to models/ after training")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    classes = PRODUCTION_9_CLASSES if args.classes == "production" else YEMEN_21_CLASSES

    manifest = train_detector(
        data_dir=args.data,
        output_dir=args.output,
        model_variant=args.variant,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        resume=args.resume,
        seed=args.seed,
        device=args.device,
        classes=classes,
        patience=args.patience,
        cache=not args.no_cache,
    )

    if args.promote:
        best_weights = args.output / "best.pt"
        if best_weights.exists():
            promote_detector(best_weights, args.models_dir)
        else:
            print("❌ No best.pt found to promote", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
