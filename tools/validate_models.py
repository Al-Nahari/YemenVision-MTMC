"""Comprehensive model validation tool for YemenVision MTMC.

Validates all models in the models/ directory against the manifest,
checks integrity, architecture, and readiness gates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Ensure project source is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yemenvision.registry import ModelRegistry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate all YemenVision models")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--trusted-only", action="store_true", default=True,
                        help="Require manifest SHA-256 match for all models")
    parser.add_argument("--json", action="store_true", help="Output JSON only")
    args = parser.parse_args()

    registry = ModelRegistry(args.models_dir, trusted_models_only=args.trusted_only)
    records = registry.discover()

    results: list[dict[str, Any]] = []
    for record in records:
        entry = {
            "name": record.path.name,
            "kind": record.kind,
            "valid": record.valid,
            "sha256": record.sha256,
            "size_bytes": record.size_bytes,
            "issues": [{"level": i.level, "message": i.message} for i in record.issues],
            "metadata": record.metadata,
        }
        results.append(entry)

    summary = {
        "total": len(results),
        "valid": sum(1 for r in results if r["valid"]),
        "invalid": sum(1 for r in results if not r["valid"]),
        "by_kind": {},
    }
    for r in results:
        k = r["kind"]
        summary["by_kind"].setdefault(k, {"total": 0, "valid": 0})
        summary["by_kind"][k]["total"] += 1
        if r["valid"]:
            summary["by_kind"][k]["valid"] += 1

    output = {"summary": summary, "models": results}

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(f"Model Validation Report — {args.models_dir}")
        print(f"{'=' * 70}")
        print(f"Total: {summary['total']} | Valid: {summary['valid']} | Invalid: {summary['invalid']}")
        print()
        for kind, stats in summary["by_kind"].items():
            print(f"  {kind}: {stats['valid']}/{stats['total']} valid")
        print()
        for r in results:
            status = "✅" if r["valid"] else "❌"
            print(f"  {status} {r['name']} [{r['kind']}] ({r['size_bytes']:,} bytes)")
            if r["sha256"]:
                print(f"      sha256: {r['sha256']}")
            for issue in r["issues"]:
                icon = "🔴" if issue["level"] == "ERROR" else "🟡"
                print(f"      {icon} {issue['level']}: {issue['message']}")
            if r["metadata"]:
                print(f"      📋 metadata: {json.dumps(r['metadata'], ensure_ascii=False)}")
            print()

    return 0 if summary["invalid"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
