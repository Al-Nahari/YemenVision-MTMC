"""YemenVision MTMC — Unified training CLI.

Usage:
  python tools/yemen_train.py --stage detector --data ./data/vehicle_crops --output runs/detector
  python tools/yemen_train.py --stage giant-reid --data ./data/yemen_reid_ids --output runs/reid --tier XL
  python tools/yemen_train.py --stage vehicle-cls --data ./data/vehicle_class_crops --output runs/vehicle
  python tools/yemen_train.py --stage plate-ocr --labels-csv ./data/plates/labels.csv --images-dir ./data/plates/images --output runs/plate
  python tools/yemen_train.py --stage mtmc --videos ./data/mtmc_videos --output runs/mtmc --detector models/detector.pt
  python tools/yemen_train.py --stage evaluate --detector-run runs/detector --reid-run runs/reid --vehicle-run runs/vehicle --ocr-run runs/plate --models-dir models --promote
  python tools/yemen_train.py --stage validate --models-dir models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def cmd_detector(args: argparse.Namespace) -> int:
    from train_detector import train_detector, PRODUCTION_9_CLASSES, YEMEN_21_CLASSES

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
    print(f"✅ Detector training complete: {manifest.get('val_metrics', {})}")
    if args.promote:
        from train_detector import promote_detector
        best = Path(args.output) / "best.pt"
        if best.exists():
            promote_detector(best, args.models_dir, canonical_name="detector.pt")
    return 0


def cmd_giant_reid(args: argparse.Namespace) -> int:
    from train_giant_reid import train_giant_reid, promote_giant_reid, BACKBONES_BY_TIER as _B

    backbones = {
        "S": [{"id": "dinov2_vitl14", "kind": "dinov2", "res": 224, "dim": 1024}],
        "L": [
            {"id": "dinov2_vitl14", "kind": "dinov2", "res": 224, "dim": 1024},
            {"id": "ViT-L-14|laion2b_s32b_b82k", "kind": "openclip", "res": 224, "dim": 768},
        ],
        "XL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
        ],
        "XXL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
            {"id": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", "kind": "timm", "res": 448, "dim": 1024},
        ],
    }[args.tier]

    manifest = train_giant_reid(
        data_dir=args.data,
        output_dir=args.output,
        backbones=backbones,
        embed_dim=args.embed_dim,
        epochs=args.epochs,
        batch=args.batch,
        views_per_image=args.views,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        fp16=not args.no_fp16,
        resume=args.resume,
    )
    print(f"✅ Giant ReID training complete: mAP={manifest.get('eval_metrics', {}).get('mAP', 0):.4f}")
    if args.promote:
        promote_giant_reid(Path(args.output) / "best.pt", args.models_dir)
    return 0


def cmd_vehicle_cls(args: argparse.Namespace) -> int:
    from train_vehicle_classifier import train_vehicle_classifier

    backbones = {
        "S": [{"id": "dinov2_vitl14", "kind": "dinov2", "res": 224, "dim": 1024}],
        "L": [
            {"id": "dinov2_vitl14", "kind": "dinov2", "res": 224, "dim": 1024},
            {"id": "ViT-L-14|laion2b_s32b_b82k", "kind": "openclip", "res": 224, "dim": 768},
        ],
        "XL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
        ],
        "XXL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
            {"id": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k", "kind": "timm", "res": 448, "dim": 1024},
        ],
    }[args.tier]

    manifest = train_vehicle_classifier(
        data_dir=args.data,
        output_dir=args.output,
        backbones=backbones,
        epochs=args.epochs,
        seed=args.seed,
        device=args.device,
        fp16=not args.no_fp16,
        min_per_class=args.min_per_class,
        unknown_threshold=args.unknown_threshold,
        promote=args.promote,
        models_dir=args.models_dir if args.promote else None,
    )
    print(f"✅ Vehicle classifier complete: accuracy={manifest.get('accuracy', 0):.4f}")
    return 0


def cmd_plate_ocr(args: argparse.Namespace) -> int:
    from train_plate_ocr import train_plate_ocr

    manifest = train_plate_ocr(
        labels_csv=args.labels_csv,
        images_dir=args.images_dir,
        output_dir=args.output,
        epochs=args.epochs,
        batch=args.batch,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        img_h=args.img_h,
        img_w=args.img_w,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        promote=args.promote,
        models_dir=args.models_dir if args.promote else None,
    )
    print(f"✅ Plate OCR complete: CER={manifest.get('cer', 0):.4f}, Exact={manifest.get('exact_match', 0):.4f}")
    return 0


def cmd_mtmc(args: argparse.Namespace) -> int:
    from train_mtmc import run_mtmc
    from train_giant_reid import GiantReIDEncoder

    backbones = {
        "S": [{"id": "dinov2_vitl14", "kind": "dinov2", "res": 224, "dim": 1024}],
        "XL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
        ],
    }.get(args.tier, {
        "XL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
        ]
    })["XL"]

    encoder = GiantReIDEncoder(
        backbones=backbones,
        embed_dim=768,
        n_ids=100,
        fp16=True,
        device=args.device,
    )

    cfg = {
        "tracker": "bytetrack.yaml",
        "det_conf": 0.25,
        "appearance_weight": args.appearance_weight,
        "plate_weight": args.plate_weight,
        "class_weight": args.class_weight,
        "plate_exact_bonus": args.plate_exact_bonus,
        "assoc_threshold": args.assoc_threshold,
        "max_gap_s": args.max_gap_s,
        "min_tracklet_len": args.min_tracklet_len,
        "max_crops_per_tracklet": 24,
        "device": args.device,
        "cam_clock_offsets": {},
    }

    manifest = run_mtmc(
        video_dir=args.videos,
        output_dir=args.output,
        detector_path=args.detector,
        encoder=encoder,
        cfg=cfg,
        max_frames_per_video=args.max_frames,
    )
    print(f"✅ MTMC complete: {manifest.get('n_tracklets', 0)} tracklets → {manifest.get('n_global_ids', 0)} global IDs")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from evaluate_and_promote import main as eval_main

    sys.argv = ["evaluate_and_promote.py"]
    if args.detector_run: sys.argv += ["--detector-run", str(args.detector_run)]
    if args.reid_run: sys.argv += ["--reid-run", str(args.reid_run)]
    if args.vehicle_run: sys.argv += ["--vehicle-run", str(args.vehicle_run)]
    if args.ocr_run: sys.argv += ["--ocr-run", str(args.ocr_run)]
    if args.baseline_reid_map is not None: sys.argv += ["--baseline-reid-map", str(args.baseline_reid_map)]
    sys.argv += ["--models-dir", str(args.models_dir)]
    if args.promote: sys.argv += ["--promote-passed"]
    return eval_main()


def cmd_validate(args: argparse.Namespace) -> int:
    from validate_models import main as validate_main
    sys.argv = ["validate_models.py", "--models-dir", str(args.models_dir)]
    if args.trusted_only: sys.argv += ["--trusted-only"]
    if args.json: sys.argv += ["--json"]
    return validate_main()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YemenVision MTMC — Unified training CLI")
    sub = parser.add_subparsers(dest="stage", required=True)

    # detector
    p = sub.add_parser("detector", help="Train vehicle detector (YOLO11)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/detector"))
    p.add_argument("--variant", type=str, default="yolo11m", choices=["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--classes", type=str, default="production", choices=["production", "yemen21"])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--promote", action="store_true")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.set_defaults(func=cmd_detector)

    # giant-reid
    p = sub.add_parser("giant-reid", help="Train Giant ReID Encoder (DINOv2 + OpenCLIP + EVA02)")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/giant_reid"))
    p.add_argument("--tier", type=str, default="XL", choices=["S", "L", "XL", "XXL"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--views", type=int, default=6)
    p.add_argument("--embed-dim", type=int, default=768)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.set_defaults(func=cmd_giant_reid)

    # vehicle-cls
    p = sub.add_parser("vehicle-cls", help="Train fine-grained vehicle classifier")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/vehicle_classifier"))
    p.add_argument("--tier", type=str, default="XL", choices=["S", "L", "XL", "XXL"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--min-per-class", type=int, default=20)
    p.add_argument("--unknown-threshold", type=float, default=0.60)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.set_defaults(func=cmd_vehicle_cls)

    # plate-ocr
    p = sub.add_parser("plate-ocr", help="Train Plate OCR (CRNN-CTC)")
    p.add_argument("--labels-csv", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/plate_ocr"))
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--img-h", type=int, default=32)
    p.add_argument("--img-w", type=int, default=128)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.set_defaults(func=cmd_plate_ocr)

    # mtmc
    p = sub.add_parser("mtmc", help="Run MTMC multi-camera tracking pipeline")
    p.add_argument("--videos", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("runs/mtmc"))
    p.add_argument("--detector", type=Path, default=None)
    p.add_argument("--tier", type=str, default="XL", choices=["S", "XL"])
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--assoc-threshold", type=float, default=0.45)
    p.add_argument("--appearance-weight", type=float, default=0.5)
    p.add_argument("--plate-weight", type=float, default=0.3)
    p.add_argument("--class-weight", type=float, default=0.15)
    p.add_argument("--plate-exact-bonus", type=float, default=0.35)
    p.add_argument("--max-gap-s", type=float, default=600.0)
    p.add_argument("--min-tracklet-len", type=int, default=8)
    p.add_argument("--max-frames", type=int, default=None)
    p.set_defaults(func=cmd_mtmc)

    # evaluate
    p = sub.add_parser("evaluate", help="Evaluate models against quality gates and promote")
    p.add_argument("--detector-run", type=Path, default=None)
    p.add_argument("--reid-run", type=Path, default=None)
    p.add_argument("--vehicle-run", type=Path, default=None)
    p.add_argument("--ocr-run", type=Path, default=None)
    p.add_argument("--baseline-reid-map", type=float, default=None)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--promote", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    # validate
    p = sub.add_parser("validate", help="Validate all models in models/ directory")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--trusted-only", action="store_true", default=True)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_validate)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
