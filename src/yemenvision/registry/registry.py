"""Professional model registry with content hashing, trusted loading, and giant encoder support.

Supports:
- YOLO detectors (21-class contract)
- Classic ReID (resnet50 + BNNeck)
- Giant ReID encoders (DINOv2-giant, OpenCLIP bigG, EVA02, fused embeddings)
- Vehicle fine-grained classifiers (taxi / hilux / daewoo bus …)
- Plate detectors and plate OCR (CRNN-CTC)
- MTMC association models
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# YemenVision 21-class detector contract (matches config.json detector_classes + extended taxonomy)
EXPECTED_DETECTOR_CLASSES = [
    "ambulance", "army vehicle", "auto rickshaw", "bicycle", "bus", "car",
    "garbagevan", "human hauler", "minibus", "minivan", "motorbike", "pickup",
    "policecar", "rickshaw", "scooter", "suv", "taxi", "three wheelers -CNG-",
    "truck", "van", "wheelbarrow",
]

# Short vehicle classes used by production detector (9 classes)
SHORT_VEHICLE_CLASSES = [
    "car", "pickup", "van", "minibus", "bus", "truck",
    "motorcycle", "bicycle", "three_wheeler",
]


@dataclass(frozen=True)
class ModelIssue:
    level: str  # "ERROR" | "WARNING"
    message: str


@dataclass
class ModelRecord:
    path: Path
    kind: str
    sha256: str | None = None
    size_bytes: int = 0
    issues: list[ModelIssue] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return not any(issue.level == "ERROR" for issue in self.issues)

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "kind": self.kind,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "valid": self.valid,
            "issues": [{"level": i.level, "message": i.message} for i in self.issues],
            "metadata": self.metadata,
        }


class ModelRegistry:
    """Read-only model discovery with content hashing and optional trusted loading.

    PyTorch checkpoints are executable pickle containers. Set ``trusted_models_only``
    (recommended) to require a manifest hash before any checkpoint deserialization.
    """

    # Supported model kinds
    KIND_DETECTOR = "detector"
    KIND_REID = "reid"
    KIND_GIANT_REID = "giant_reid"
    KIND_VEHICLE_CLASSIFIER = "vehicle_classifier"
    KIND_PLATE_DETECTOR = "plate_detector"
    KIND_PLATE_OCR = "plate_ocr"
    KIND_REID_ATTRIBUTE = "reid_attribute"

    # Preferred filenames per kind (in priority order)
    _PREFERRED: dict[str, tuple[str, ...]] = {
        # Prefer the fully-trained detector_best.pt (40MB) over the small detector.pt (5MB)
        # for better detection accuracy. New checkpoints can be selected via YV_DETECTOR_MODEL.
        KIND_DETECTOR: ("detector_best.pt", "detector.pt", "best.pt", "detection_yolo11s_best.pt"),
        KIND_REID: ("reid_0.pt", "reid_best.pt", "reid_bot_best.pt"),
        KIND_GIANT_REID: ("giant_reid.pt", "reid_giant.pt", "giant_encoder.pt"),
        KIND_VEHICLE_CLASSIFIER: ("vehicle_classifier.pt", "vehicle_cls.pt", "vehicle_type_cls.pt"),
        KIND_PLATE_DETECTOR: ("plate_detector.pt", "plate_best.pt"),
        KIND_PLATE_OCR: ("plate_ocr.pt", "plate_ocr_best.pt"),
        KIND_REID_ATTRIBUTE: ("vehicle_attributes.pt",),
    }

    def __init__(
        self,
        models_dir: str | Path | None = None,
        manifest_name: str = "manifest.json",
        trusted_models_only: bool = False,
    ) -> None:
        self.models_dir = Path(models_dir or os.getenv("YV_MODELS_DIR", "models")).expanduser().resolve()
        self.manifest_path = self.models_dir / manifest_name
        self.trusted_models_only = trusted_models_only
        self._manifest = self._read_manifest()
        self._hash_cache: dict[tuple[str, int, int], str] = {}
        self._records: list[ModelRecord] | None = None

    # ------------------------------------------------------------------ manifest
    def _read_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        try:
            value = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _expected_hash(self, name: str) -> str | None:
        # Support both the legacy "models" key and the current "files" key.
        for section in ("files", "models"):
            value = self._manifest.get(section, {}).get(name)
            if isinstance(value, dict):
                return value.get("sha256")
            if isinstance(value, str):
                return value
        return None

    def _revoked_reason(self, name: str) -> str | None:
        """Return a human-readable reason when the manifest revokes a model."""
        revoked = self._manifest.get("revoked")
        if isinstance(revoked, dict):
            reason = revoked.get(name)
            if reason is None:
                return None
            return str(reason) if reason else "revoked by manifest.json"
        if isinstance(revoked, list) and name in revoked:
            return "revoked by manifest.json"
        return None

    # ------------------------------------------------------------------ hashing
    def sha256(self, path: Path) -> str:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._hash_cache:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            self._hash_cache[key] = digest.hexdigest()
        return self._hash_cache[key]

    # ------------------------------------------------------------------ kind detection
    @staticmethod
    def _kind(path: Path) -> str:
        name = path.name.lower()
        if name.startswith("reid_attr_") or name == "vehicle_attributes.pt":
            return ModelRegistry.KIND_REID_ATTRIBUTE
        if "giant" in name and ("reid" in name or "encoder" in name):
            return ModelRegistry.KIND_GIANT_REID
        if "reid" in name:
            return ModelRegistry.KIND_REID
        if "vehicle_class" in name or "vehicle_type" in name or "vehicle_cls" in name:
            return ModelRegistry.KIND_VEHICLE_CLASSIFIER
        if "plate_ocr" in name:
            return ModelRegistry.KIND_PLATE_OCR
        if "plate" in name:
            return ModelRegistry.KIND_PLATE_DETECTOR
        return ModelRegistry.KIND_DETECTOR

    # ------------------------------------------------------------------ record building
    def _base_record(self, path: Path) -> ModelRecord:
        record = ModelRecord(path=path, kind=self._kind(path), size_bytes=path.stat().st_size)
        record.sha256 = self.sha256(path)

        if path.name.lower().endswith("_last.pt"):
            record.issues.append(ModelIssue("ERROR", "checkpoint *_last.pt is not valid for inference"))

        revoked = self._revoked_reason(path.name)
        if revoked:
            record.issues.append(ModelIssue("ERROR", f"model is revoked: {revoked}"))

        # vehicle_attributes.pt is an auxiliary model, not invalid for inference generally
        if record.kind == ModelRegistry.KIND_REID_ATTRIBUTE and path.name == "vehicle_attributes.pt":
            pass
        elif record.kind == ModelRegistry.KIND_REID_ATTRIBUTE:
            record.issues.append(ModelIssue("ERROR", "synthetic attribute checkpoint is not production ReID"))

        expected = self._expected_hash(path.name)
        if expected and expected != record.sha256:
            record.issues.append(ModelIssue("ERROR", "SHA-256 does not match manifest.json"))
        if self.trusted_models_only and expected != record.sha256:
            record.issues.append(ModelIssue("ERROR", "trusted_models_only requires a matching manifest SHA-256"))
        elif not expected and self._manifest.get("models"):
            record.issues.append(ModelIssue("WARNING", "model is absent from manifest.json"))
        return record

    def discover(self, refresh: bool = False) -> list[ModelRecord]:
        if self._records is not None and not refresh:
            return self._records
        if not self.models_dir.exists():
            self._records = []
            return self._records

        records: list[ModelRecord] = []
        for path in sorted(self.models_dir.glob("*.pt")):
            record = self._base_record(path)
            if record.valid and (self.trusted_models_only or self._expected_hash(path.name) == record.sha256):
                inspected = self.validate_checkpoint(path, _hash_already_computed=True)
                record.metadata.update(inspected.metadata)
                record.issues.extend(inspected.issues)
            records.append(record)
        self._records = records
        return records

    # ------------------------------------------------------------------ selection
    def select(self, kind: str, name: str | None = None) -> ModelRecord:
        records = [r for r in self.discover() if r.kind == kind and (name is None or r.path.name == name)]
        preferred = self._PREFERRED.get(kind, set())
        records.sort(key=lambda r: (preferred.index(r.path.name) if r.path.name in preferred else len(preferred), r.path.name))
        if not records:
            raise FileNotFoundError(f"No {kind} model found in {self.models_dir}")

        invalid = []
        for record in records:
            if record.valid:
                return record
            invalid.append(f"{record.path.name}: " + "; ".join(i.message for i in record.issues))
        raise ValueError(
            f"No valid {kind} model found in {self.models_dir} — " + "; ".join(invalid)
        )

    # ------------------------------------------------------------------ checkpoint validation
    def validate_checkpoint(self, path: str | Path, _hash_already_computed: bool = False) -> ModelRecord:
        target = Path(path)
        if not target.exists():
            return ModelRecord(target, self._kind(target), issues=[ModelIssue("ERROR", "file does not exist")])
        record = self._base_record(target)
        if not record.valid:
            return record
        if self.trusted_models_only and self._expected_hash(target.name) != record.sha256:
            record.issues.append(ModelIssue("ERROR", "refusing torch.load for an untrusted checkpoint"))
            return record

        # Modern PyTorch checkpoints are ZIP archives. Detect truncated downloads before torch.load.
        if not zipfile.is_zipfile(target):
            record.issues.append(ModelIssue(
                "ERROR",
                "checkpoint is not a valid PyTorch ZIP archive (truncated or corrupted); "
                "replace the file with a verified export",
            ))
            return record

        try:
            import torch
        except ImportError:
            record.issues.append(ModelIssue("ERROR", "torch is not installed; checkpoint internals could not be validated"))
            return record

        try:
            checkpoint = torch.load(target, map_location="cpu", weights_only=False)
        except Exception as exc:
            record.issues.append(ModelIssue("ERROR", f"checkpoint could not be read: {exc}"))
            return record

        if record.kind == ModelRegistry.KIND_DETECTOR:
            self._validate_detector(record, checkpoint)
        elif record.kind == ModelRegistry.KIND_REID:
            self._validate_classic_reid(record, checkpoint)
        elif record.kind == ModelRegistry.KIND_GIANT_REID:
            self._validate_giant_reid(record, checkpoint)
        elif record.kind == ModelRegistry.KIND_VEHICLE_CLASSIFIER:
            self._validate_vehicle_classifier(record, checkpoint)
        elif record.kind == ModelRegistry.KIND_PLATE_DETECTOR:
            self._validate_plate_detector(record, checkpoint)
        elif record.kind == ModelRegistry.KIND_PLATE_OCR:
            self._validate_plate_ocr(record, checkpoint)
        else:
            # reid_attribute or other auxiliary models
            pass
        return record

    # ------------------------------------------------------------------ per-kind validators
    @staticmethod
    def _validate_detector(record: ModelRecord, checkpoint: Any) -> None:
        model = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
        names = getattr(model, "names", None) or (checkpoint.get("names") if isinstance(checkpoint, dict) else None)
        if names is not None:
            actual = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
            record.metadata["classes"] = actual
            record.metadata["num_classes"] = len(actual)
            # Accept either the full 21-class contract or the short 9-class production set
            if actual != EXPECTED_DETECTOR_CLASSES and actual != SHORT_VEHICLE_CLASSES:
                record.issues.append(
                    ModelIssue("ERROR", f"detector class names do not match contract; got {len(actual)} classes: {actual[:5]}…")
                )
        else:
            record.issues.append(ModelIssue("WARNING", "detector class names were not found in checkpoint"))

    @staticmethod
    def _validate_classic_reid(record: ModelRecord, checkpoint: Any) -> None:
        cfg = checkpoint.get("cfg") if isinstance(checkpoint, dict) else None
        state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(cfg, dict) or cfg.get("backbone") != "resnet50" or tuple(cfg.get("size", ())) != (224, 224):
            record.issues.append(ModelIssue("ERROR", "ReID cfg must declare resnet50 and size (224, 224)"))
        keys = set(state or {})
        if not any(k.startswith("backbone.") for k in keys) or not any(k.startswith(("bn.", "bnneck.")) for k in keys):
            record.issues.append(ModelIssue("ERROR", "ReID checkpoint must contain backbone and BNNeck weights"))
        record.metadata["backbone"] = cfg.get("backbone") if isinstance(cfg, dict) else None
        record.metadata["embed_dim"] = cfg.get("embed_dim") if isinstance(cfg, dict) else None

    @staticmethod
    def _validate_giant_reid(record: ModelRecord, checkpoint: Any) -> None:
        cfg = checkpoint.get("cfg") if isinstance(checkpoint, dict) else None
        state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(cfg, dict):
            record.issues.append(ModelIssue("ERROR", "giant ReID checkpoint must contain cfg"))
            return
        backbones = cfg.get("backbones", [])
        if not isinstance(backbones, list) or len(backbones) == 0:
            record.issues.append(ModelIssue("ERROR", "giant ReID cfg must declare non-empty backbones list"))
        record.metadata["backbones"] = backbones
        record.metadata["embed_dim"] = cfg.get("embed_dim")
        record.metadata["fusion"] = cfg.get("fusion", "concat_l2")
        keys = set(state or {})
        if not any(k.startswith(("backbone.", "encoder.", "fusion.", "head.")) for k in keys):
            record.issues.append(ModelIssue("ERROR", "giant ReID checkpoint must contain backbone/encoder/fusion/head weights"))

    @staticmethod
    def _validate_vehicle_classifier(record: ModelRecord, checkpoint: Any) -> None:
        cfg = checkpoint.get("cfg") if isinstance(checkpoint, dict) else None
        state = checkpoint.get("state_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(cfg, dict):
            record.issues.append(ModelIssue("ERROR", "vehicle classifier checkpoint must contain cfg"))
            return
        record.metadata["num_classes"] = cfg.get("num_classes")
        record.metadata["classes"] = cfg.get("classes")
        record.metadata["backbone"] = cfg.get("backbone")
        keys = set(state or {})
        if not keys:
            record.issues.append(ModelIssue("ERROR", "vehicle classifier checkpoint has no state_dict weights"))

    @staticmethod
    def _validate_plate_detector(record: ModelRecord, checkpoint: Any) -> None:
        model = checkpoint.get("model") if isinstance(checkpoint, dict) else checkpoint
        names = getattr(model, "names", None) or (checkpoint.get("names") if isinstance(checkpoint, dict) else None)
        if names is not None:
            actual = [names[i] for i in range(len(names))] if isinstance(names, dict) else list(names)
            record.metadata["classes"] = actual
            record.metadata["num_classes"] = len(actual)
        else:
            record.issues.append(ModelIssue("WARNING", "plate detector class names were not found in checkpoint"))

    @staticmethod
    def _validate_plate_ocr(record: ModelRecord, checkpoint: Any) -> None:
        cfg = checkpoint.get("cfg") if isinstance(checkpoint, dict) else None
        if isinstance(cfg, dict):
            record.metadata["charset_size"] = cfg.get("charset_size")
            record.metadata["img_height"] = cfg.get("img_height")
            record.metadata["img_width"] = cfg.get("img_width")
        else:
            record.issues.append(ModelIssue("WARNING", "plate OCR checkpoint cfg not found"))
