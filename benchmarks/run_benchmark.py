"""Small dependency-light benchmark for the pipeline's stage timing contract."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

STAGES = ("decode", "preprocess", "detection", "tracking", "ocr", "reid", "encode", "db", "total")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def run_once(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    objects = int(cfg["objects"])
    width, height = int(cfg["width"]), int(cfg["height"])
    stage_values = {stage: [] for stage in STAGES}
    for _ in range(int(cfg["frames"])):
        started = time.perf_counter()
        t = time.perf_counter()
        frame = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        stage_values["decode"].append(time.perf_counter() - t)
        t = time.perf_counter()
        normalized = frame.astype(np.float32) / 255.0
        stage_values["preprocess"].append(time.perf_counter() - t)
        t = time.perf_counter()
        # Deterministic detector-shaped output, intentionally not a model accuracy test.
        detections = np.empty((objects, 6), dtype=np.float32)
        detections[:, :4] = rng.random((objects, 4), dtype=np.float32)
        detections[:, 4] = 0.9
        detections[:, 5] = np.arange(objects, dtype=np.float32) % 3
        stage_values["detection"].append(time.perf_counter() - t)
        t = time.perf_counter()
        tracks = detections[:, :4].copy()
        tracks[:, 0::2] *= width
        tracks[:, 1::2] *= height
        stage_values["tracking"].append(time.perf_counter() - t)
        t = time.perf_counter()
        if cfg.get("ocr"):
            _ = [f"TEST-{int(box[0]) % 10000:04d}" for box in tracks]
        stage_values["ocr"].append(time.perf_counter() - t)
        t = time.perf_counter()
        if cfg.get("reid"):
            _ = normalized[:: max(1, height // 32), :: max(1, width // 32)].mean(axis=(0, 1))
        stage_values["reid"].append(time.perf_counter() - t)
        t = time.perf_counter()
        encoded = tracks.tolist()
        stage_values["encode"].append(time.perf_counter() - t)
        t = time.perf_counter()
        _ = json.dumps({"tracks": encoded}, separators=(",", ":"))
        stage_values["db"].append(time.perf_counter() - t)
        stage_values["total"].append(time.perf_counter() - started)
    return {stage: stage_values[stage] for stage in STAGES}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--reid", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/latest.json"))
    args = parser.parse_args()
    cfg: dict[str, Any] = {}
    if args.scenario:
        cfg = json.loads(args.scenario.read_text(encoding="utf-8"))
    cfg.update({key: value for key, value in {
        "frames": args.frames, "warmup": args.warmup, "repeats": args.repeats,
    }.items() if value is not None})
    if args.ocr:
        cfg["ocr"] = True
    if args.reid:
        cfg["reid"] = True
    cfg.setdefault("seed", 42); cfg.setdefault("frames", 120); cfg.setdefault("warmup", 10)
    cfg.setdefault("repeats", 3); cfg.setdefault("width", 320); cfg.setdefault("height", 192)
    cfg.setdefault("objects", 6); cfg.setdefault("ocr", False); cfg.setdefault("reid", False)
    if min(int(cfg["frames"]), int(cfg["repeats"]), int(cfg["warmup"])) < 0:
        parser.error("frames, repeats, and warmup must be non-negative (repeats must be positive)")
    if int(cfg["repeats"]) < 1:
        parser.error("repeats must be positive")
    for i in range(int(cfg["warmup"])):
        run_once({**cfg, "frames": 1}, int(cfg["seed"]) + i)
    runs = [run_once(cfg, int(cfg["seed"]) + 1000 + i) for i in range(int(cfg["repeats"]))]
    summary: dict[str, Any] = {}
    for stage in STAGES:
        values = [sample for run in runs for sample in run[stage]]
        summary[stage] = {"count": len(values), "mean_ms": float(np.mean(values) * 1000),
                          "median_ms": median(values) * 1000,
                          "p50_ms": percentile(values, 50) * 1000,
                          "p95_ms": percentile(values, 95) * 1000,
                          "p99_ms": percentile(values, 99) * 1000}
    total_seconds = sum(sum(run["total"]) for run in runs)
    total_frames = int(cfg["frames"]) * int(cfg["repeats"])
    result = {"schema_version": 1, "workload": {"kind": "synthetic", "name": cfg.get("name", "custom")},
              "config": cfg, "environment": {"python": sys.version, "numpy": np.__version__,
              "platform": platform.platform()}, "summary": summary,
              "throughput_fps": total_frames / total_seconds if total_seconds else 0.0,
              "reproducibility": {"config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle); writer.writerow(["stage", "count", "mean_ms", "p50_ms", "p95_ms", "p99_ms"])
        for stage, values in summary.items():
            writer.writerow([stage, values["count"], values["mean_ms"], values["p50_ms"], values["p95_ms"], values["p99_ms"]])
    print(json.dumps({"json": str(args.output), "csv": str(csv_path), "throughput_fps": result["throughput_fps"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
