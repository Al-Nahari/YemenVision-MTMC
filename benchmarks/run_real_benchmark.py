"""Benchmark the real OfflinePipeline on an authorized local video.

The video stays outside Git. This command measures actual detector/tracker/ReID
latency and writes a reproducible JSON/CSV report.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), p)) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--camera-id", default="benchmark")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/real.json"))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.55)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--with-reid", action="store_true")
    parser.add_argument("--no-flip-tta", action="store_true")
    args = parser.parse_args()
    if args.frames < 1 or args.stride < 1:
        parser.error("--frames and --stride must be positive")

    from yemenvision.detection import VehicleDetector
    from yemenvision.pipeline import OfflinePipeline
    from yemenvision.registry import ModelRegistry
    from yemenvision.tracking import IoUTracker

    registry = ModelRegistry(args.models_dir, trusted_models_only=True)
    detector_record = registry.select("detector")
    reid_record = registry.select("reid") if args.with_reid else None
    detector = VehicleDetector(
        detector_record.path, confidence=args.confidence, iou=args.iou, imgsz=args.imgsz,
        device=args.device, amp=args.device.startswith("cuda") or args.device == "auto",
    )
    encoder = None
    if reid_record:
        from yemenvision.reid import ReIDEncoder
        encoder = ReIDEncoder(reid_record.path, device=args.device, flip_tta=not args.no_flip_tta)
    tracker = IoUTracker(match_thresh=0.8, track_buffer=50, new_track_thresh=args.confidence)
    output_dir = args.output.parent / f"real_run_{int(time.time())}"
    pipeline = OfflinePipeline(
        detector, tracker, encoder,
        model_metadata={"detector": detector_record.as_dict(), "reid": reid_record.as_dict() if reid_record else None},
    )
    started = time.perf_counter()
    result = pipeline.run(
        args.video, camera_id=args.camera_id, output_dir=output_dir,
        vid_stride=args.stride, max_frames=args.frames,
        config={"device": args.device, "imgsz": args.imgsz, "confidence": args.confidence,
                "iou": args.iou, "with_reid": args.with_reid, "flip_tta": not args.no_flip_tta},
    )
    elapsed = time.perf_counter() - started
    payload: dict[str, Any] = {
        "schema_version": 1,
        "baseline_eligible": bool(result.get("frames_decoded", 0) > 0 and result.get("status") == "COMPLETED"),
        "workload": {"kind": "real_offline_pipeline", "video": str(args.video.resolve())},
        "environment": {"python": sys.version, "platform": platform.platform()},
        "config": {"frames": args.frames, "stride": args.stride, "device": args.device,
                   "imgsz": args.imgsz, "with_reid": args.with_reid, "flip_tta": not args.no_flip_tta},
        "result": result,
        "wall_elapsed_seconds": elapsed,
        "throughput_fps": result.get("fps", 0.0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "seconds", "milliseconds_per_processed_frame"])
        frames = max(1, int(result.get("frames_processed", 0)))
        for stage, seconds in result.get("timings", {}).items():
            writer.writerow([stage, seconds, seconds * 1000 / frames])
        writer.writerow(["decoded_frames", result.get("frames_decoded", 0), ""])
        writer.writerow(["frames_with_detections", result.get("frames_with_detections", 0), ""])
    print(json.dumps({"json": str(args.output), "csv": str(args.output.with_suffix('.csv')),
                      "throughput_fps": result.get("fps", 0.0)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
