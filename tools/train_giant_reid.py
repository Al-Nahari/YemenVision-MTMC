"""Professional Giant ReID Encoder training for YemenVision MTMC.

Supports fused embeddings from multiple backbones:
- DINOv2 (vitl14, vitg14)
- OpenCLIP (ViT-L-14, ViT-bigG-14)
- EVA02 (eva02_large_patch14_448)

Losses: ID (CrossEntropy) + Batch-hard Triplet + Circle Loss
Evaluation: mAP, CMC (Rank-1/5/10), bootstrap CI
Split: identity-based (no leakage)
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
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

try:
    import timm
    import open_clip
except ImportError as exc:
    print(f"⚠️ Optional dependencies missing: {exc}")
    timm = None
    open_clip = None


# ---------------------------------------------------------------------------
# Model architectures
# ---------------------------------------------------------------------------
class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(
            x.clamp(min=self.eps).pow(self.p),
            (x.size(-2), x.size(-1))
        ).pow(1.0 / self.p).flatten(1)


class GiantReIDEncoder(nn.Module):
    """Fused giant encoder: DINOv2 + OpenCLIP + EVA02 -> shared embedding -> BNNeck -> classifier."""

    def __init__(self, backbones: list[dict], embed_dim: int = 768, n_ids: int = 100,
                 fusion: str = "concat_l2", fp16: bool = True, device: str = "cuda"):
        super().__init__()
        self.backbones = nn.ModuleList()
        self.transforms = []
        self.dims = []
        self.fusion = fusion
        self.device = device
        self.fp16 = fp16 and device == "cuda"

        IN_MEAN, IN_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

        for spec in backbones:
            kind = spec["kind"]
            mid = spec["id"]
            res = spec.get("res", 224)
            dim = spec.get("dim", 768)

            if kind == "dinov2":
                m = torch.hub.load("facebookresearch/dinov2", mid)
                mean, std = IN_MEAN, IN_STD
            elif kind == "openclip":
                assert open_clip is not None, "open_clip_torch required"
                name, tag = mid.split("|")
                m, _, pre = open_clip.create_model_and_transforms(name, pretrained=tag)
                mean, std = CLIP_MEAN, CLIP_STD
                self.transforms.append(pre)
                self.dims.append(dim)
                self.backbones.append(m.to(device))
                continue
            elif kind == "timm":
                assert timm is not None, "timm required"
                m = timm.create_model(mid, pretrained=True, num_classes=0)
                from timm.data import resolve_data_config
                cfgm = resolve_data_config({}, model=m)
                mean, std = cfgm["mean"], cfgm["std"]
            else:
                raise ValueError(f"Unsupported backbone kind: {kind}")

            m.to(device).eval()
            if self.fp16:
                m = m.half()
            self.backbones.append(m)
            self.transforms.append(T.Compose([
                T.Resize((res, res)),
                T.ToTensor(),
                T.Normalize(mean, std),
            ]))
            self.dims.append(dim)

        total_dim = sum(self.dims)
        self.pre = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, 2048),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(2048, embed_dim),
        )
        self.bn = nn.BatchNorm1d(embed_dim)
        self.bn.bias.requires_grad_(False)
        self.cls = nn.Linear(embed_dim, n_ids, bias=False)

    @torch.no_grad()
    def extract_features(self, images: list[Image.Image]) -> np.ndarray:
        """Extract normalized fused embeddings from PIL images."""
        outs = []
        for m, tf in zip(self.backbones, self.transforms):
            batch = torch.stack([tf(im.convert("RGB")) for im in images]).to(self.device)
            if self.fp16:
                batch = batch.half()
            with torch.autocast("cuda", dtype=torch.float16, enabled=(self.device == "cuda")):
                f = m(batch)
                if f.dim() > 2:
                    f = f.flatten(1)
                f = F.normalize(f, dim=1)
            outs.append(f.float().cpu().numpy())
        fused = np.concatenate(outs, axis=1)
        fused = fused / (np.linalg.norm(fused, axis=1, keepdims=True) + 1e-9)
        return fused

    def forward(self, x: torch.Tensor):
        """x: fused feature vector (batch, total_dim)"""
        f = self.pre(x)
        g = self.bn(f)
        return F.normalize(f, dim=1), g, self.cls(g)


class ReIDDataset(Dataset):
    def __init__(self, samples: list[dict], transform, views_per_image: int = 4):
        self.samples = samples
        self.transform = transform
        self.views_per_image = views_per_image

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("RGB")
        views = []
        for _ in range(self.views_per_image):
            views.append(self.transform(image))
        return torch.stack(views), sample["pid_idx"], sample["cam_idx"], idx


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------
def batch_hard_triplet(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.3):
    d = 1 - embeddings @ embeddings.T  # cosine distance
    same = labels[:, None] == labels[None, :]
    # hardest positive: max distance among same identity
    dp = d.masked_fill(~same, -1).max(1).values
    # hardest negative: min distance among different identity
    dn = d.masked_fill(same, 9).min(1).values
    return F.relu(dp - dn + margin).mean()


def circle_loss(embeddings: torch.Tensor, labels: torch.Tensor, m: float = 0.25, gamma: float = 64.0):
    s = embeddings @ embeddings.T
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=embeddings.device)
    pos = same & ~eye
    neg = ~same

    ap = F.relu(1 + m - s.detach())
    an = F.relu(s.detach() + m)

    lp = (-gamma * ap * s).exp().sum() / max(pos.sum().item(), 1)
    ln = (gamma * an * s).exp().sum() / max(neg.sum().item(), 1)
    return F.softplus(lp + ln)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def eval_reid(dist: np.ndarray, q_pids: np.ndarray, q_cams: np.ndarray,
              g_pids: np.ndarray, g_cams: np.ndarray) -> dict[str, float]:
    aps, cmc = [], np.zeros(dist.shape[1])
    n_ok = 0
    for i in range(dist.shape[0]):
        order = np.argsort(dist[i])
        keep = ~((g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i]))
        o = order[keep]
        match = (g_pids[o] == q_pids[i]).astype(np.int32)
        if match.sum() == 0:
            continue
        n_ok += 1
        hit = np.cumsum(match)
        prec = hit / (np.arange(len(match)) + 1)
        aps.append(float((prec * match).sum() / match.sum()))
        first = int(np.argmax(match))
        cmc[first:] += 1
    n_ok = max(n_ok, 1)
    return {
        "mAP": float(np.mean(aps)) if aps else float("nan"),
        "rank1": float(cmc[0] / n_ok),
        "rank5": float(cmc[min(4, len(cmc) - 1)] / n_ok),
        "rank10": float(cmc[min(9, len(cmc) - 1)] / n_ok),
        "n_queries": n_ok,
    }


def bootstrap_ci_map(dist, q_pids, q_cams, g_pids, g_cams, B: int = 200, seed: int = 42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        sel = rng.integers(0, dist.shape[0], dist.shape[0])
        vals.append(eval_reid(dist[sel], q_pids[sel], q_cams[sel], g_pids, g_cams)["mAP"])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------
def build_reid_table(root: Path) -> list[dict]:
    rows = []
    if not root.exists():
        return rows
    # VeRi-776 layout: image_train/image_query/image_test with names 0001_c001_...
    import re as _re
    veri_images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
    if veri_images and any("image_train" in str(p).lower() or "image_query" in str(p).lower() or "image_test" in str(p).lower() for p in veri_images):
        for p in sorted(veri_images):
            match = _re.search(r"(\d{4})_c(\d{3})_", p.name, _re.IGNORECASE)
            if not match:
                continue
            rows.append({
                "path": str(p),
                "pid": f"veri_{int(match.group(1)):04d}",
                "cam": f"veri_c{int(match.group(2)):03d}",
                "source": "veri",
            })
        return rows

    for d in sorted([x for x in root.iterdir() if x.is_dir()]):
        pid = f"yem_{d.name}"
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                import re as _re
                m = _re.search(r'c(\d+)', p.stem)
                cam = f"yem_c{m.group(1) if m else 0}"
                rows.append({"path": str(p), "pid": pid, "cam": cam, "source": "yemen"})
    return rows


def split_by_identity(rows: list[dict], test_ratio: float = 0.3, seed: int = 42):
    pids = sorted(set(r["pid"] for r in rows))
    rng = random.Random(seed)
    rng.shuffle(pids)
    n_test = max(1, int(len(pids) * test_ratio)) if len(pids) >= 6 else 0
    test_pids = set(pids[:n_test])
    train = [r for r in rows if r["pid"] not in test_pids]
    test = [r for r in rows if r["pid"] in test_pids]
    return train, test, test_pids


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_giant_reid(
    data_dir: Path,
    output_dir: Path,
    backbones: list[dict],
    embed_dim: int = 768,
    epochs: int = 30,
    batch: int = 32,
    views_per_image: int = 6,
    lr: float = 1e-4,
    seed: int = 42,
    device: str = "cuda",
    fp16: bool = True,
    resume: bool = True,
    margin: float = 0.3,
    circle_m: float = 0.25,
    circle_gamma: float = 64.0,
    lambda_id: float = 1.0,
    lambda_tri: float = 1.0,
    lambda_circle: float = 1.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    rows = build_reid_table(data_dir)
    if len(rows) == 0:
        raise ValueError(f"No ReID images found in {data_dir}")

    train_rows, test_rows, test_pids = split_by_identity(rows, test_ratio=0.3, seed=seed)

    # Map pids to indices
    train_pids = sorted(set(r["pid"] for r in train_rows))
    pid2idx = {pid: i for i, pid in enumerate(train_pids)}
    for r in train_rows:
        r["pid_idx"] = pid2idx[r["pid"]]
        r["cam_idx"] = hash(r["cam"]) % 1000  # simple cam hash

    n_ids = len(train_pids)
    print(f"📊 ReID dataset: {len(rows)} total, {len(train_rows)} train, {len(test_rows)} test, {n_ids} train IDs, {len(test_pids)} test IDs")

    # Build model
    model = GiantReIDEncoder(
        backbones=backbones,
        embed_dim=embed_dim,
        n_ids=n_ids,
        fp16=fp16,
        device=device,
    ).to(device)
    # Backbones are frozen feature extractors; keep their normalization/dropout
    # deterministic while training the projection and metric-learning head.
    for backbone in model.backbones:
        backbone.eval()
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)

    # Resume
    start_epoch = 0
    if resume:
        ckpt_path = output_dir / "best.pt"
        if ckpt_path.exists():
            print(f"🔄 Resuming from {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Transforms for training views
    train_tf = T.Compose([
        T.RandomResizedCrop((224, 224), scale=(0.55, 1.0), ratio=(0.7, 1.4)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.45, 0.45, 0.45, 0.04),
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    train_dataset = ReIDDataset(train_rows, train_tf, views_per_image=views_per_image)
    train_loader = DataLoader(train_dataset, batch_size=batch, shuffle=True, num_workers=4, drop_last=True)

    best_map = 0.0
    history = []

    for epoch in range(start_epoch, epochs):
        model.train()
        for backbone in model.backbones:
            backbone.eval()
        epoch_losses = {"id": 0.0, "tri": 0.0, "circle": 0.0, "total": 0.0}
        n_batches = 0

        for views, pids, cams, idxs in train_loader:
            b, v, c, h, w = views.shape
            views = views.view(b * v, c, h, w).to(device)
            pids = pids.repeat_interleave(v).to(device)

            # Extract fused backbone features (no grad)
            with torch.no_grad():
                feats = []
                for m, tf in zip(model.backbones, model.transforms):
                    # Use raw backbone forward on resized images
                    resized = T.Resize((224, 224))(views)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda" and fp16)):
                        f = m(resized)
                    if f.dim() > 2:
                        f = f.flatten(1)
                    feats.append(F.normalize(f.float(), dim=1))
                # Projection head remains FP32 for stable metric-learning loss.
                fused = torch.cat(feats, dim=1).float()

            norm_emb, g, logits = model(fused)

            loss_id = F.cross_entropy(logits, pids)
            loss_tri = batch_hard_triplet(norm_emb, pids, margin=margin)
            loss_circ = circle_loss(norm_emb, pids, m=circle_m, gamma=circle_gamma)
            loss = lambda_id * loss_id + lambda_tri * loss_tri + lambda_circle * loss_circ

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_losses["id"] += loss_id.item()
            epoch_losses["tri"] += loss_tri.item()
            epoch_losses["circle"] += loss_circ.item()
            epoch_losses["total"] += loss.item()
            n_batches += 1

        scheduler.step()

        for k in epoch_losses:
            epoch_losses[k] /= max(n_batches, 1)

        history.append({"epoch": epoch, **epoch_losses})
        print(f"Epoch {epoch:03d}: id={epoch_losses['id']:.4f} tri={epoch_losses['tri']:.4f} "
              f"circle={epoch_losses['circle']:.4f} total={epoch_losses['total']:.4f}")

        # Save checkpoint
        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "cfg": {
                "backbones": backbones,
                "embed_dim": embed_dim,
                "n_ids": n_ids,
                "fusion": model.fusion,
            },
        }, run_dir / f"epoch_{epoch:03d}.pt")

        if epoch % 5 == 0 or epoch == epochs - 1:
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "cfg": {
                    "backbones": backbones,
                    "embed_dim": embed_dim,
                    "n_ids": n_ids,
                    "fusion": model.fusion,
                },
            }, output_dir / "last.pt")

    # Final evaluation on test set (identity split)
    model.eval()
    # Extract test embeddings
    test_embeddings = []
    test_pids_list = []
    test_cams_list = []
    with torch.no_grad():
        for r in test_rows:
            img = Image.open(r["path"]).convert("RGB")
            # Simple center crop + resize
            tf = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
            batch = tf(img).unsqueeze(0).to(device)
            if fp16:
                batch = batch.half()
            feats = []
            for m, tfm in zip(model.backbones, model.transforms):
                resized = T.Resize((224, 224))(batch)
                with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda" and fp16)):
                    f = m(resized)
                if f.dim() > 2:
                    f = f.flatten(1)
                feats.append(F.normalize(f.float(), dim=1))
            fused = torch.cat(feats, dim=1).float()
            norm_emb, _, _ = model(fused)
            test_embeddings.append(norm_emb.cpu().numpy()[0])
            test_pids_list.append(r["pid"])
            test_cams_list.append(r["cam"])

    test_embeddings = np.stack(test_embeddings)
    test_pids_arr = np.array(test_pids_list)
    test_cams_arr = np.array(test_cams_list)

    # Compute distance matrix (cosine)
    dist = 1 - test_embeddings @ test_embeddings.T

    eval_metrics = eval_reid(dist, test_pids_arr, test_cams_arr, test_pids_arr, test_cams_arr)
    ci_low, ci_high = bootstrap_ci_map(dist, test_pids_arr, test_cams_arr, test_pids_arr, test_cams_arr)
    eval_metrics["mAP_ci95"] = [ci_low, ci_high]

    print(f"📊 ReID Evaluation: mAP={eval_metrics['mAP']:.4f} (95% CI: {ci_low:.4f}-{ci_high:.4f}), "
          f"Rank-1={eval_metrics['rank1']:.4f}, Rank-5={eval_metrics['rank5']:.4f}, Rank-10={eval_metrics['rank10']:.4f}")

    # Save best model
    torch.save({
        "epoch": epochs - 1,
        "state_dict": model.state_dict(),
        "cfg": {
            "backbones": backbones,
            "embed_dim": embed_dim,
            "n_ids": n_ids,
            "fusion": model.fusion,
        },
    }, output_dir / "best.pt")
    shutil.copy2(output_dir / "best.pt", output_dir / "reid_giant.pt")

    # Save manifest
    manifest = {
        "run_id": run_id,
        "backbones": backbones,
        "embed_dim": embed_dim,
        "n_ids": n_ids,
        "epochs": epochs,
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "test_ids": len(test_pids),
        "eval_metrics": eval_metrics,
        "history": history,
        "best_weights": str(output_dir / "best.pt"),
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    return manifest


def promote_giant_reid(weights_path: Path, models_dir: Path) -> dict[str, Any]:
    from tools.promote_model import promote
    models_dir.mkdir(parents=True, exist_ok=True)
    result = promote(
        source=weights_path,
        models_dir=models_dir,
        canonical_name="giant_reid.pt",
        kind="giant_reid",
        origin=str(weights_path),
    )
    print(f"✅ Giant ReID promoted: giant_reid.pt (sha256={result['sha256'][:16]}...)")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Giant ReID Encoder (DINOv2 + OpenCLIP + EVA02)")
    parser.add_argument("--data", type=Path, required=True, help="Path to ReID dataset (subfolders = IDs)")
    parser.add_argument("--output", type=Path, default=Path("runs/giant_reid"), help="Output directory")
    parser.add_argument("--tier", type=str, default="XL", choices=["S", "L", "XL", "XXL"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--views", type=int, default=6, help="Views per image for data augmentation")
    parser.add_argument("--embed-dim", type=int, default=768)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-fp16", action="store_true", help="Disable mixed precision")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--promote", action="store_true", help="Promote best weights to models/")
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

    if args.promote:
        promote_giant_reid(args.output / "best.pt", args.models_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
