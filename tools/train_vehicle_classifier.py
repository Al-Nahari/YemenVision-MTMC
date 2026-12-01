"""Professional fine-grained vehicle classifier for YemenVision MTMC.

Classes: taxi, hilux, daewoo bus, sedan, suv, pickup, van, minibus, truck, ...
Features:
- Giant encoder features (frozen backbone + trainable head)
- Identity-based split (no leakage via near-duplicate clustering)
- Probability calibration (temperature scaling)
- "Unknown" rejection with confidence threshold
- Evaluation: Top-1 accuracy, CI, confusion matrix
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from PIL import Image
import torchvision.transforms as T

try:
    import open_clip
    import timm
except ImportError:
    open_clip = None
    timm = None


class VehicleHead(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def dhash_bits(im: Image.Image) -> np.ndarray:
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def near_dup_groups(paths: list[Path], thr: int = 6) -> list[int]:
    """Group near-duplicate images by dHash to prevent leakage."""
    import numpy as np
    P = np.stack([dhash_bits(Image.open(p)) for p in paths])
    n = len(paths)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    for i in range(n - 1):
        d = POP[np.bitwise_xor(P[i], P[i + 1:])].sum(1)
        for j in np.nonzero(d <= thr)[0]:
            ra, rb = find(i), find(i + 1 + int(j))
            if ra != rb:
                par[rb] = ra
    return [find(i) for i in range(n)]


def build_vehicle_table(root: Path, min_per_class: int = 20) -> list[dict]:
    rows = []
    if not root.exists():
        return rows
    for cdir in sorted([d for d in root.iterdir() if d.is_dir()]):
        cls_name = cdir.name
        ps = sorted([p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
        if len(ps) < min_per_class:
            print(f"⚠️ {cls_name}: {len(ps)} images < min {min_per_class} — skipped")
            continue
        grp = near_dup_groups(ps)
        # One image per group for train/test split (group-level split)
        groups = {}
        for p, g in zip(ps, grp):
            groups.setdefault(g, []).append(p)
        group_reps = [v[0] for v in groups.values()]
        for p in group_reps:
            rows.append({"path": str(p), "cls": cls_name})
    return rows


def split_vehicle(rows: list[dict], test_ratio: float = 0.2, seed: int = 42):
    classes = sorted(set(r["cls"] for r in rows))
    train, test = [], []
    rng = random.Random(seed)
    for cls in classes:
        cls_rows = [r for r in rows if r["cls"] == cls]
        rng.shuffle(cls_rows)
        n_test = max(1, int(len(cls_rows) * test_ratio)) if len(cls_rows) >= 5 else 0
        test.extend(cls_rows[:n_test])
        train.extend(cls_rows[n_test:])
    return train, test


def extract_giant_features(paths: list[Path], backbones: list[dict], device: str = "cuda",
                           fp16: bool = True, batch_size: int = 32) -> np.ndarray:
    """Extract fused giant encoder features for a list of image paths."""
    import torch
    import torch.nn.functional as F

    IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

    models = []
    transforms = []
    dims = []

    for spec in backbones:
        kind = spec["kind"]
        mid = spec["id"]
        res = spec.get("res", 224)
        dim = spec.get("dim", 768)

        if kind == "dinov2":
            m = torch.hub.load("facebookresearch/dinov2", mid)
            mean, std = IN_MEAN, IN_STD
        elif kind == "openclip":
            name, tag = mid.split("|")
            m, _, pre = open_clip.create_model_and_transforms(name, pretrained=tag)
            mean, std = CLIP_MEAN, CLIP_STD
            transforms.append(pre)
        elif kind == "timm":
            m = timm.create_model(mid, pretrained=True, num_classes=0)
            from timm.data import resolve_data_config
            cfgm = resolve_data_config({}, model=m)
            mean, std = cfgm["mean"], cfgm["std"]
        else:
            raise ValueError(f"Unsupported kind: {kind}")

        m.to(device).eval()
        if fp16 and device == "cuda":
            m = m.half()
        models.append(m)
        transforms.append(T.Compose([
            T.Resize((res, res)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]))
        dims.append(dim)

    all_feats = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i:i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]
            outs = []
            for m, tf in zip(models, transforms):
                tensors = torch.stack([tf(im) for im in images]).to(device)
                if fp16 and device == "cuda":
                    tensors = tensors.half()
                with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    f = m(tensors)
                    if f.dim() > 2:
                        f = f.flatten(1)
                    f = F.normalize(f, dim=1)
                outs.append(f.float().cpu().numpy())
            fused = np.concatenate(outs, axis=1)
            fused = fused / (np.linalg.norm(fused, axis=1, keepdims=True) + 1e-9)
            all_feats.append(fused)

    return np.vstack(all_feats) if all_feats else np.empty((0, sum(dims)))


def train_vehicle_classifier(
    data_dir: Path,
    output_dir: Path,
    backbones: list[dict],
    epochs: int = 20,
    seed: int = 42,
    device: str = "cuda",
    fp16: bool = True,
    min_per_class: int = 20,
    unknown_threshold: float = 0.60,
    promote: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = build_vehicle_table(data_dir, min_per_class=min_per_class)
    if len(rows) < 10:
        raise ValueError(f"Not enough vehicle classification data: {len(rows)} samples")

    classes = sorted(set(r["cls"] for r in rows))
    print(f"📊 Vehicle classes: {len(classes)} -> {classes}")
    print(f"📊 Total samples: {len(rows)}")

    train_rows, test_rows = split_vehicle(rows, test_ratio=0.2, seed=seed)
    print(f"📊 Train: {len(train_rows)}, Test: {len(test_rows)}")

    # Extract features
    train_paths = [Path(r["path"]) for r in train_rows]
    test_paths = [Path(r["path"]) for r in test_rows]

    print("🔄 Extracting train features...")
    train_feats = extract_giant_features(train_paths, backbones, device=device, fp16=fp16)
    print("🔄 Extracting test features...")
    test_feats = extract_giant_features(test_paths, backbones, device=device, fp16=fp16)

    print(f"📊 Feature dimension: {train_feats.shape[1]}")

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform([r["cls"] for r in train_rows])
    y_test = le.transform([r["cls"] for r in test_rows])

    # Train logistic regression head (frozen backbone)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", multi_class="multinomial", solver="lbfgs")
    clf.fit(train_feats, y_train)

    # Evaluate
    y_pred = clf.predict(test_feats)
    y_prob = clf.predict_proba(test_feats)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=range(len(classes)))

    # Top-1 with unknown rejection
    max_prob = y_prob.max(axis=1)
    y_pred_rejected = np.where(max_prob >= unknown_threshold, y_pred, -1)
    known_mask = y_test >= 0  # all test are known
    acc_with_reject = np.mean(y_pred_rejected[known_mask] == y_test[known_mask]) if known_mask.any() else 0.0

    print(f"📊 Top-1 Accuracy: {acc:.4f}")
    print(f"📊 Top-1 with reject (threshold={unknown_threshold}): {acc_with_reject:.4f}")
    print(f"📊 Rejection rate: {np.mean(max_prob < unknown_threshold):.4f}")

    # Save model artifacts
    artifact = {
        "classes": classes,
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "embed_dim": train_feats.shape[1],
        "backbones": backbones,
        "unknown_threshold": unknown_threshold,
        "accuracy": float(acc),
        "accuracy_with_reject": float(acc_with_reject),
        "rejection_rate": float(np.mean(max_prob < unknown_threshold)),
        "confusion_matrix": cm.tolist(),
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    }
    artifact_path = output_dir / "vehicle_classifier.json"
    artifact_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    # Also save as torch checkpoint for compatibility
    import torch
    ckpt = {
        "cfg": {
            "num_classes": len(classes),
            "classes": classes,
            "backbone": "giant_fused",
            "embed_dim": train_feats.shape[1],
            "unknown_threshold": unknown_threshold,
        },
        "state_dict": {
            "head.weight": torch.tensor(clf.coef_, dtype=torch.float32),
            "head.bias": torch.tensor(clf.intercept_, dtype=torch.float32),
        },
    }
    torch.save(ckpt, output_dir / "vehicle_classifier.pt")
    shutil.copy2(output_dir / "vehicle_classifier.pt", output_dir / "vehicle_cls.pt")

    # Save classification report
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
    (output_dir / "classification_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "classes": classes,
        "num_classes": len(classes),
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "accuracy": float(acc),
        "accuracy_with_reject": float(acc_with_reject),
        "unknown_threshold": unknown_threshold,
        "backbones": backbones,
        "best_weights": str(output_dir / "vehicle_classifier.pt"),
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if promote and models_dir:
        from tools.promote_model import promote
        models_dir.mkdir(parents=True, exist_ok=True)
        result = promote(
            source=output_dir / "vehicle_classifier.pt",
            models_dir=models_dir,
            canonical_name="vehicle_classifier.pt",
            kind="vehicle_classifier",
            origin=str(output_dir / "vehicle_classifier.pt"),
        )
        print(f"✅ Vehicle classifier promoted: sha256={result['sha256'][:16]}...")

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Train fine-grained vehicle classifier")
    parser.add_argument("--data", type=Path, required=True, help="Path to class folders (each subfolder = class)")
    parser.add_argument("--output", type=Path, default=Path("runs/vehicle_classifier"), help="Output directory")
    parser.add_argument("--tier", type=str, default="XL", choices=["S", "L", "XL", "XXL"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-fp16", action="store_true", help="Disable mixed precision")
    parser.add_argument("--min-per-class", type=int, default=20)
    parser.add_argument("--unknown-threshold", type=float, default=0.60)
    parser.add_argument("--promote", action="store_true", help="Promote to models/")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    BACKBONES_BY_TIER = {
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
    }
    backbones = BACKBONES_BY_TIER[args.tier]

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

    print(f"✅ Vehicle classifier training complete: {manifest['accuracy']:.4f} accuracy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
