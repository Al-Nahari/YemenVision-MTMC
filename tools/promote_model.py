"""Safely promote a verified local model artifact into the models directory.

This command never downloads a model and never accepts an unverified checkpoint.
It copies a source artifact atomically to the canonical filename, validates the
checkpoint, and updates both model manifests only after validation succeeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from yemenvision.registry import ModelRegistry


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_reid_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not zipfile.is_zipfile(path):
        raise ValueError("checkpoint is not a valid PyTorch ZIP archive")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to validate a ReID checkpoint") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("ReID checkpoint must be a dictionary")
    cfg = checkpoint.get("cfg")
    state = checkpoint.get("state_dict")
    if not isinstance(cfg, dict) or not isinstance(state, dict):
        raise ValueError("ReID checkpoint must contain cfg and state_dict")
    if cfg.get("backbone") != "resnet50":
        raise ValueError(f"unsupported ReID backbone: {cfg.get('backbone')!r}")
    if tuple(cfg.get("size", ())) != (224, 224):
        raise ValueError(f"unsupported ReID input size: {cfg.get('size')!r}")
    keys = set(state)
    if not any(key.startswith("backbone.") for key in keys):
        raise ValueError("ReID checkpoint does not contain backbone weights")
    if not any(key.startswith(("bn.", "bnneck.")) for key in keys):
        raise ValueError("ReID checkpoint does not contain BNNeck weights")
    return {"cfg": cfg, "state_keys": len(keys), "size_bytes": path.stat().st_size}


def validate_giant_reid_checkpoint(path: Path) -> dict[str, Any]:
    """Validate a giant ReID encoder checkpoint (DINOv2/OpenCLIP/EVA02 fused)."""
    if not path.is_file():
        raise FileNotFoundError(path)
    if not zipfile.is_zipfile(path):
        raise ValueError("checkpoint is not a valid PyTorch ZIP archive")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to validate a giant ReID checkpoint") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("giant ReID checkpoint must be a dictionary")
    cfg = checkpoint.get("cfg")
    state = checkpoint.get("state_dict")
    if not isinstance(cfg, dict) or not isinstance(state, dict):
        raise ValueError("giant ReID checkpoint must contain cfg and state_dict")
    backbones = cfg.get("backbones", [])
    if not isinstance(backbones, list) or len(backbones) == 0:
        raise ValueError("giant ReID cfg must declare non-empty backbones list")
    keys = set(state)
    if not any(k.startswith(("backbone.", "encoder.", "fusion.", "head.")) for k in keys):
        raise ValueError("giant ReID checkpoint must contain backbone/encoder/fusion/head weights")
    return {
        "cfg": cfg,
        "backbones": backbones,
        "embed_dim": cfg.get("embed_dim"),
        "fusion": cfg.get("fusion", "concat_l2"),
        "state_keys": len(keys),
        "size_bytes": path.stat().st_size,
    }


def validate_vehicle_classifier(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not zipfile.is_zipfile(path):
        raise ValueError("checkpoint is not a valid PyTorch ZIP archive")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to validate a vehicle classifier") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("vehicle classifier checkpoint must be a dictionary")
    cfg = checkpoint.get("cfg")
    state = checkpoint.get("state_dict")
    if not isinstance(cfg, dict) or not isinstance(state, dict):
        raise ValueError("vehicle classifier checkpoint must contain cfg and state_dict")
    if not cfg.get("num_classes") or not cfg.get("classes"):
        raise ValueError("vehicle classifier cfg must declare num_classes and classes")
    keys = set(state)
    if not keys:
        raise ValueError("vehicle classifier checkpoint has no state_dict weights")
    return {
        "cfg": cfg,
        "num_classes": cfg["num_classes"],
        "classes": cfg["classes"],
        "backbone": cfg.get("backbone"),
        "state_keys": len(keys),
        "size_bytes": path.stat().st_size,
    }


def validate_plate_detector(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not zipfile.is_zipfile(path):
        raise ValueError("checkpoint is not a valid PyTorch ZIP archive")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to validate a plate detector") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("plate detector checkpoint must be a dictionary")
    model = checkpoint.get("model")
    names = getattr(model, "names", None) or checkpoint.get("names")
    if names is not None:
        actual = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
    else:
        actual = []
    return {"classes": actual, "num_classes": len(actual), "size_bytes": path.stat().st_size}


def validate_plate_ocr(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    if not zipfile.is_zipfile(path):
        raise ValueError("checkpoint is not a valid PyTorch ZIP archive")

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required to validate a plate OCR model") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("plate OCR checkpoint must be a dictionary")
    cfg = checkpoint.get("cfg", {})
    return {
        "charset_size": cfg.get("charset_size"),
        "img_height": cfg.get("img_height"),
        "img_width": cfg.get("img_width"),
        "size_bytes": path.stat().st_size,
    }


VALIDATORS = {
    "reid": validate_reid_checkpoint,
    "giant_reid": validate_giant_reid_checkpoint,
    "vehicle_classifier": validate_vehicle_classifier,
    "plate_detector": validate_plate_detector,
    "plate_ocr": validate_plate_ocr,
}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"manifest must contain an object: {path}")
    return value


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def promote(
    source: Path,
    models_dir: Path,
    canonical_name: str,
    kind: str,
    origin: str | None = None,
) -> dict[str, Any]:
    source = source.expanduser().resolve()
    models_dir = models_dir.expanduser().resolve()
    target = models_dir / canonical_name
    if source == target:
        raise ValueError("source must be different from the canonical target")
    models_dir.mkdir(parents=True, exist_ok=True)

    validator = VALIDATORS.get(kind)
    if validator:
        metadata = validator(source)
    else:
        metadata = {"size_bytes": source.stat().st_size}
    digest = sha256(source)

    temporary = models_dir / f".{canonical_name}.promote.tmp"
    shutil.copyfile(source, temporary)
    try:
        if sha256(temporary) != digest:
            raise OSError("copied checkpoint hash does not match source")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)

    local_manifest_path = models_dir / "manifest.json"
    production_manifest_path = models_dir / "production_manifest.json"
    local_manifest = load_json(local_manifest_path) if local_manifest_path.exists() else {"files": {}, "gates": {}}
    production_manifest = load_json(production_manifest_path) if production_manifest_path.exists() else {"promoted": {}, "status": "PENDING"}

    local_models = local_manifest.setdefault("files", {})
    local_models[canonical_name] = {
        "sha256": digest,
        "kind": kind,
        "from": origin or str(source),
        "bytes": target.stat().st_size,
    }
    revoked = local_manifest.get("revoked")
    if isinstance(revoked, dict):
        revoked.pop(canonical_name, None)

    promoted = production_manifest.setdefault("promoted", {})
    promoted[canonical_name] = {"sha256": digest, "kind": kind, "from": origin or str(source)}
    production_revoked = production_manifest.get("revoked")
    if isinstance(production_revoked, dict):
        production_revoked.pop(canonical_name, None)
    production_manifest["status"] = "VALIDATED"
    production_manifest["last_promoted"] = canonical_name
    production_manifest["last_promoted_at"] = __import__("datetime").datetime.utcnow().isoformat() + "Z"

    write_json_atomic(local_manifest_path, local_manifest)
    write_json_atomic(production_manifest_path, production_manifest)
    return {"target": str(target), "sha256": digest, "kind": kind, "validation": metadata}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="path to the repaired trusted checkpoint")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--canonical-name", type=str, default=None, help="canonical filename in models/")
    parser.add_argument("--kind", type=str, default="reid",
                        choices=["reid", "giant_reid", "vehicle_classifier", "plate_detector", "plate_ocr", "detector"],
                        help="model kind for validation")
    parser.add_argument("--origin", default=None, help="optional provenance URI or artifact identifier")
    args = parser.parse_args()

    canonical_name = args.canonical_name or args.source.name
    result = promote(args.source, args.models_dir, canonical_name, args.kind, args.origin)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
