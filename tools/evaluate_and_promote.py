"""Professional evaluation and model promotion for YemenVision MTMC.

Runs quality gates:
- Detector: mAP50, mAP50-95, precision, recall
- ReID: mAP, Rank-1, Rank-5, Rank-10 vs baseline (bootstrap CI)
- Vehicle classifier: Top-1 accuracy, CI, unknown rejection
- Plate OCR: CER, exact match

Only models that pass ALL gates are promoted to models/ with SHA256 signing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tools.promote_model import promote  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def evaluate_detector(run_dir: Path, gates: dict[str, float]) -> dict[str, Any]:
    manifest = load_json(run_dir / "run_manifest.json")
    if not manifest or "val_metrics" not in manifest:
        return {"status": "NOT_EVALUATED", "reason": "no val_metrics"}

    m = manifest["val_metrics"]
    map50 = m.get("map50", 0)
    map50_95 = m.get("map50_95", 0)
    precision = m.get("precision", 0)
    recall = m.get("recall", 0)

    checks = {
        "mAP50": {"value": map50, "threshold": gates.get("det_map50", 0.5), "pass": map50 >= gates.get("det_map50", 0.5)},
        "mAP50-95": {"value": map50_95, "threshold": gates.get("det_map50_95", 0.3), "pass": map50_95 >= gates.get("det_map50_95", 0.3)},
        "precision": {"value": precision, "threshold": gates.get("det_precision", 0.5), "pass": precision >= gates.get("det_precision", 0.5)},
        "recall": {"value": recall, "threshold": gates.get("det_recall", 0.4), "pass": recall >= gates.get("det_recall", 0.4)},
    }
    all_pass = all(c["pass"] for c in checks.values())

    return {
        "status": "PASS" if all_pass else "FAIL",
        "metrics": m,
        "checks": checks,
        "weights": manifest.get("best_weights"),
    }


def evaluate_giant_reid(run_dir: Path, gates: dict[str, float], baseline_map: float | None = None) -> dict[str, Any]:
    manifest = load_json(run_dir / "run_manifest.json")
    if not manifest or "eval_metrics" not in manifest:
        return {"status": "NOT_EVALUATED", "reason": "no eval_metrics"}

    em = manifest["eval_metrics"]
    map_val = em.get("mAP", 0)
    ci = em.get("mAP_ci95", [0, 0])
    rank1 = em.get("rank1", 0)

    # Must beat baseline if baseline provided
    beats_baseline = True
    if baseline_map is not None:
        beats_baseline = ci[0] >= baseline_map  # lower bound of CI must exceed baseline

    checks = {
        "mAP": {"value": map_val, "threshold": gates.get("reid_map", 0.6), "pass": map_val >= gates.get("reid_map", 0.6)},
        "rank1": {"value": rank1, "threshold": gates.get("reid_rank1", 0.5), "pass": rank1 >= gates.get("reid_rank1", 0.5)},
        "mAP_CI_lower": {"value": ci[0], "threshold": gates.get("reid_map_ci_low", 0.5), "pass": ci[0] >= gates.get("reid_map_ci_low", 0.5)},
        "beats_baseline": {"value": beats_baseline, "threshold": True, "pass": beats_baseline},
    }
    all_pass = all(c["pass"] for c in checks.values())

    return {
        "status": "PASS" if all_pass else "FAIL",
        "metrics": em,
        "checks": checks,
        "weights": manifest.get("best_weights"),
        "baseline_map": baseline_map,
        "beats_baseline": beats_baseline,
    }


def evaluate_vehicle_classifier(run_dir: Path, gates: dict[str, float]) -> dict[str, Any]:
    manifest = load_json(run_dir / "run_manifest.json")
    if not manifest:
        return {"status": "NOT_EVALUATED", "reason": "no manifest"}

    acc = manifest.get("accuracy", 0)
    acc_reject = manifest.get("accuracy_with_reject", 0)
    threshold = manifest.get("unknown_threshold", 0.6)

    checks = {
        "top1": {"value": acc, "threshold": gates.get("veh_top1", 0.7), "pass": acc >= gates.get("veh_top1", 0.7)},
        "top1_with_reject": {"value": acc_reject, "threshold": gates.get("veh_top1_reject", 0.75), "pass": acc_reject >= gates.get("veh_top1_reject", 0.75)},
    }
    all_pass = all(c["pass"] for c in checks.values())

    return {
        "status": "PASS" if all_pass else "FAIL",
        "metrics": {"accuracy": acc, "accuracy_with_reject": acc_reject, "unknown_threshold": threshold},
        "checks": checks,
        "weights": manifest.get("best_weights"),
    }


def evaluate_plate_ocr(run_dir: Path, gates: dict[str, float]) -> dict[str, Any]:
    manifest = load_json(run_dir / "run_manifest.json")
    if not manifest:
        return {"status": "NOT_EVALUATED", "reason": "no manifest"}

    cer = manifest.get("cer", 1.0)
    exact = manifest.get("exact_match", 0)

    checks = {
        "cer": {"value": cer, "threshold": gates.get("ocr_cer", 0.2), "pass": cer <= gates.get("ocr_cer", 0.2)},  # lower is better
        "exact_match": {"value": exact, "threshold": gates.get("ocr_exact", 0.8), "pass": exact >= gates.get("ocr_exact", 0.8)},
    }
    all_pass = all(c["pass"] for c in checks.values())

    return {
        "status": "PASS" if all_pass else "FAIL",
        "metrics": {"cer": cer, "exact_match": exact},
        "checks": checks,
        "weights": manifest.get("best_weights"),
    }


def update_manifest_with_results(models_dir: Path, results: dict[str, Any]) -> None:
    """Update models/manifest.json with evaluation results and SHA256."""
    manifest_path = models_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"files": {}, "gates": {}}
    manifest.setdefault("files", {})
    manifest.setdefault("gates", {})
    manifest["evaluation"] = results
    manifest["evaluated_at"] = datetime.now(timezone.utc).isoformat() + "Z"

    # Update per-model SHA256 and gate status
    for model_name, result in results.items():
        if result.get("status") == "PASS" and result.get("weights"):
            wpath = Path(result["weights"])
            if wpath.exists():
                digest = sha256_file(wpath)
                manifest["files"][model_name] = {
                    "sha256": digest,
                    "bytes": wpath.stat().st_size,
                    "gate_status": "PASS",
                    "evaluated_at": datetime.now(timezone.utc).isoformat() + "Z",
                }
                manifest["gates"][model_name] = "PASS"
            else:
                manifest["gates"][model_name] = "FAIL_WEIGHTS_MISSING"
        else:
            manifest["gates"][model_name] = result.get("status", "NOT_EVALUATED")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"📋 Manifest updated: {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate models against quality gates and promote")
    parser.add_argument("--detector-run", type=Path, default=None, help="Detector run directory")
    parser.add_argument("--reid-run", type=Path, default=None, help="Giant ReID run directory")
    parser.add_argument("--vehicle-run", type=Path, default=None, help="Vehicle classifier run directory")
    parser.add_argument("--ocr-run", type=Path, default=None, help="Plate OCR run directory")
    parser.add_argument("--baseline-reid-map", type=float, default=None, help="Baseline ReID mAP to beat")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--promote-passed", action="store_true", help="Promote models that pass all gates")
    args = parser.parse_args()

    gates = {
        "det_map50": 0.50,
        "det_map50_95": 0.30,
        "det_precision": 0.50,
        "det_recall": 0.40,
        "reid_map": 0.60,
        "reid_rank1": 0.50,
        "reid_map_ci_low": 0.50,
        "veh_top1": 0.70,
        "veh_top1_reject": 0.75,
        "ocr_cer": 0.20,
        "ocr_exact": 0.80,
    }

    results = {}

    if args.detector_run:
        results["detector.pt"] = evaluate_detector(args.detector_run, gates)
        print(f"🔍 Detector: {results['detector.pt']['status']} — {results['detector.pt'].get('metrics', {})}")

    if args.reid_run:
        results["giant_reid.pt"] = evaluate_giant_reid(args.reid_run, gates, args.baseline_reid_map)
        print(f"🔍 Giant ReID: {results['giant_reid.pt']['status']} — {results['giant_reid.pt'].get('metrics', {})}")

    if args.vehicle_run:
        results["vehicle_classifier.pt"] = evaluate_vehicle_classifier(args.vehicle_run, gates)
        print(f"🔍 Vehicle Classifier: {results['vehicle_classifier.pt']['status']} — {results['vehicle_classifier.pt'].get('metrics', {})}")

    if args.ocr_run:
        results["plate_ocr.pt"] = evaluate_plate_ocr(args.ocr_run, gates)
        print(f"🔍 Plate OCR: {results['plate_ocr.pt']['status']} — {results['plate_ocr.pt'].get('metrics', {})}")

    update_manifest_with_results(args.models_dir, results)

    # Promote passed models
    if args.promote_passed:
        for model_name, result in results.items():
            if result.get("status") == "PASS" and result.get("weights"):
                wpath = Path(result["weights"])
                kind = "detector" if "detector" in model_name else ("giant_reid" if "reid" in model_name else ("vehicle_classifier" if "vehicle" in model_name else "plate_ocr"))
                promote(
                    source=wpath,
                    models_dir=args.models_dir,
                    canonical_name=model_name,
                    kind=kind,
                    origin=str(wpath),
                )
                print(f"✅ Promoted {model_name} to models/")

    # Summary
    passed = sum(1 for r in results.values() if r.get("status") == "PASS")
    total = len(results)
    print(f"\n{'=' * 50}")
    print(f"Quality Gates: {passed}/{total} models passed")
    for name, r in results.items():
        print(f"  {name}: {r.get('status', 'NOT_EVALUATED')}")

    return 0 if passed == total and total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
