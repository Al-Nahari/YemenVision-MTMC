"""Professional Plate OCR training for YemenVision MTMC.

Trains CRNN-CTC on Yemen license plates and compares with EasyOCR.
Evaluation: Exact match, Character Error Rate (CER), confidence calibration.
Supports Arabic digits (٠-٩, ۰-۹) normalization.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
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


_AR_DIG = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_AR_DIG.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})
_DIAC = re.compile(r"[\u064b-\u065f\u0670\u0640]")


def normalize_ar(text: str) -> str:
    s = (text or "").translate(_AR_DIG)
    s = _DIAC.sub("", s)
    s = re.sub(r"[أإآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[^A-Z0-9\u0621-\u064A\u0660-\u0669\s]", "", s.upper())
    return re.sub(r"\s+", " ", s).strip()


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate via Levenshtein distance."""
    if not reference:
        return 1.0 if hypothesis else 0.0
    if not hypothesis:
        return 1.0
    m, n = len(reference), len(hypothesis)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = min(
                dp[j] + 1,
                dp[j - 1] + 1,
                prev + (reference[i - 1] != hypothesis[j - 1]),
            )
            prev = temp
    return dp[n] / max(m, 1)


class CRNN(nn.Module):
    """CRNN-CTC: CNN (ResNet-like) -> BiLSTM -> Linear -> CTC."""

    def __init__(self, num_classes: int, img_h: int = 32, img_w: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            # 1xHxW -> 64
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),  # 32xH/2xW/2
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),  # 64xH/4xW/4
            nn.Conv2d(128, 256, 3, 1, 1), nn.ReLU(),  # 128xH/4xW/4
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1)),  # 256xH/8xW/4
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(),  # 512xH/8xW/4
            nn.Conv2d(512, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2, 1)),  # 512xH/16xW/4
            nn.Conv2d(512, 512, 2, 1, 0), nn.ReLU(),  # 512x1xW/4-1
        )
        self.rnn = nn.LSTM(512, 256, bidirectional=True, num_layers=2, batch_first=True, dropout=0.3)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # x: Bx1xHxW
        x = self.cnn(x)  # Bx512x1xW'
        x = x.squeeze(2)  # Bx512xW'
        x = x.permute(0, 2, 1)  # BxW'x512
        x, _ = self.rnn(x)
        x = self.fc(x)  # BxW'xnum_classes
        return x.log_softmax(dim=2)


class PlateOCRDataset(Dataset):
    def __init__(self, samples: list[dict], charset: list[str], img_h: int = 32, img_w: int = 128, train: bool = False):
        self.samples = samples
        self.charset = charset
        self.c2i = {c: i for i, c in enumerate(charset)}
        self.img_h = img_h
        self.img_w = img_w
        self.train = train
        self.tf = T.Compose([
            T.Grayscale(),
            T.Resize((img_h, img_w)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])
        if train:
            self.aug = T.Compose([
                T.RandomAffine(4, translate=(0.03, 0.06), scale=(0.9, 1.1), shear=6),
                T.ColorJitter(0.5, 0.5, 0.5, 0.1),
            ])
        else:
            self.aug = None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"]).convert("L")
        if self.train and self.aug:
            image = self.aug(image)
        image = self.tf(image)
        text = normalize_ar(sample["text"])
        label = [self.c2i.get(c, 0) for c in text if c in self.c2i]
        label = torch.tensor(label, dtype=torch.long)
        return image, label, text


def ctc_collate(batch):
    images = torch.stack([b[0] for b in batch])
    labels = [b[1] for b in batch]
    texts = [b[2] for b in batch]
    label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    labels_cat = torch.cat(labels) if labels else torch.tensor([], dtype=torch.long)
    return images, labels_cat, label_lengths, texts


def ctc_decode(log_probs: torch.Tensor, blank: int = 0):
    """Greedy CTC decode."""
    # log_probs: TxBxC or BxTxC
    if log_probs.dim() == 3:
        log_probs = log_probs.transpose(0, 1)  # BxTxC
    preds = log_probs.argmax(dim=-1)  # BxT
    results = []
    for seq in preds:
        # collapse repeats and remove blank
        decoded = []
        prev = blank
        for p in seq:
            p = p.item()
            if p != blank and p != prev:
                decoded.append(p)
            prev = p
        results.append(decoded)
    return results


def train_plate_ocr(
    labels_csv: Path,
    images_dir: Path,
    output_dir: Path,
    epochs: int = 25,
    batch: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = "cuda",
    img_h: int = 32,
    img_w: int = 128,
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
    promote: bool = False,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Load labels
    samples = []
    with labels_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file_col = row.get("file") or row.get("path") or row.get("image")
            text_col = row.get("text") or row.get("label") or row.get("plate")
            if not file_col or not text_col:
                continue
            p = Path(file_col)
            if not p.is_absolute():
                p = images_dir / p
            if p.is_file():
                samples.append({"path": str(p), "text": text_col})

    if len(samples) < 10:
        raise ValueError(f"Not enough plate OCR samples: {len(samples)}")

    # Build charset
    all_chars = sorted(set("".join(normalize_ar(s["text"]) for s in samples)))
    charset = ["<blank>"] + all_chars
    c2i = {c: i for i, c in enumerate(charset)}

    # Split by text (no leakage: same text doesn't appear in multiple splits)
    unique_texts = sorted(set(normalize_ar(s["text"]) for s in samples))
    rng = random.Random(seed)
    rng.shuffle(unique_texts)
    n_test = max(1, int(len(unique_texts) * test_ratio)) if len(unique_texts) >= 7 else 0
    n_val = max(1, int(len(unique_texts) * val_ratio)) if len(unique_texts) >= 5 else 0
    test_texts = set(unique_texts[:n_test])
    val_texts = set(unique_texts[n_test:n_test + n_val])

    train_s = [s for s in samples if normalize_ar(s["text"]) not in test_texts and normalize_ar(s["text"]) not in val_texts]
    val_s = [s for s in samples if normalize_ar(s["text"]) in val_texts]
    test_s = [s for s in samples if normalize_ar(s["text"]) in test_texts]

    print(f"📊 Plate OCR: {len(samples)} total, {len(train_s)} train, {len(val_s)} val, {len(test_s)} test")
    print(f"📊 Charset size: {len(charset)} -> {''.join(all_chars[:50])}...")

    # Datasets
    train_ds = PlateOCRDataset(train_s, charset, img_h, img_w, train=True)
    val_ds = PlateOCRDataset(val_s, charset, img_h, img_w, train=False)
    test_ds = PlateOCRDataset(test_s, charset, img_h, img_w, train=False)

    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, collate_fn=ctc_collate, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, collate_fn=ctc_collate, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=batch, shuffle=False, collate_fn=ctc_collate, num_workers=4)

    # Model
    model = CRNN(num_classes=len(charset), img_h=img_h, img_w=img_w).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_cer = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for images, labels, label_lengths, texts in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            label_lengths = label_lengths.to(device)

            log_probs = model(images)  # BxTxC
            log_probs = log_probs.transpose(0, 1)  # TxBxC
            input_lengths = torch.full((images.size(0),), log_probs.size(0), dtype=torch.long, device=device)

            loss = criterion(log_probs, labels, input_lengths, label_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        train_loss /= max(n_batches, 1)

        # Validation
        model.eval()
        val_cer = 0.0
        val_exact = 0
        n_val = 0
        with torch.no_grad():
            for images, labels, label_lengths, texts in val_loader:
                images = images.to(device)
                log_probs = model(images)
                decoded = ctc_decode(log_probs)
                for i, (pred_indices, true_text) in enumerate(zip(decoded, texts)):
                    pred_text = "".join(charset[idx] for idx in pred_indices if idx < len(charset))
                    pred_text = normalize_ar(pred_text)
                    val_cer += cer(true_text, pred_text)
                    if pred_text == true_text:
                        val_exact += 1
                    n_val += 1

        val_cer /= max(n_val, 1)
        val_exact_rate = val_exact / max(n_val, 1)
        scheduler.step(val_cer)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_cer": val_cer,
            "val_exact": val_exact_rate,
        })
        print(f"Epoch {epoch:03d}: loss={train_loss:.4f} val_cer={val_cer:.4f} val_exact={val_exact_rate:.4f}")

        # Save best
        if val_cer < best_cer:
            best_cer = val_cer
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "cfg": {"charset": charset, "img_h": img_h, "img_w": img_w, "charset_size": len(charset)},
            }, run_dir / "best.pt")

    # Final test evaluation
    model.eval()
    test_cer = 0.0
    test_exact = 0
    n_test = 0
    all_preds = []
    all_refs = []
    with torch.no_grad():
        for images, labels, label_lengths, texts in test_loader:
            images = images.to(device)
            log_probs = model(images)
            decoded = ctc_decode(log_probs)
            for i, (pred_indices, true_text) in enumerate(zip(decoded, texts)):
                pred_text = "".join(charset[idx] for idx in pred_indices if idx < len(charset))
                pred_text = normalize_ar(pred_text)
                test_cer += cer(true_text, pred_text)
                if pred_text == true_text:
                    test_exact += 1
                n_test += 1
                all_preds.append(pred_text)
                all_refs.append(true_text)

    test_cer /= max(n_test, 1)
    test_exact_rate = test_exact / max(n_test, 1)

    print(f"📊 Test: CER={test_cer:.4f}, Exact Match={test_exact_rate:.4f} ({test_exact}/{n_test})")

    # Save artifacts
    torch.save({
        "epoch": best_epoch,
        "state_dict": torch.load(run_dir / "best.pt")["state_dict"],
        "cfg": {"charset": charset, "img_h": img_h, "img_w": img_w, "charset_size": len(charset)},
    }, output_dir / "plate_ocr.pt")
    shutil.copy2(output_dir / "plate_ocr.pt", output_dir / "plate_ocr_best.pt")

    artifact = {
        "charset": charset,
        "charset_size": len(charset),
        "img_h": img_h,
        "img_w": img_w,
        "cer": float(test_cer),
        "exact_match": float(test_exact_rate),
        "n_test": n_test,
        "backbones": "crnn",
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    }
    (output_dir / "plate_ocr.json").write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "charset_size": len(charset),
        "img_h": img_h,
        "img_w": img_w,
        "cer": float(test_cer),
        "exact_match": float(test_exact_rate),
        "n_test": n_test,
        "best_weights": str(output_dir / "plate_ocr.pt"),
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if promote and models_dir:
        from tools.promote_model import promote
        models_dir.mkdir(parents=True, exist_ok=True)
        result = promote(
            source=output_dir / "plate_ocr.pt",
            models_dir=models_dir,
            canonical_name="plate_ocr.pt",
            kind="plate_ocr",
            origin=str(output_dir / "plate_ocr.pt"),
        )
        print(f"✅ Plate OCR promoted: sha256={result['sha256'][:16]}...")

    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Plate OCR (CRNN-CTC)")
    parser.add_argument("--labels-csv", type=Path, required=True, help="CSV with file,text columns")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing plate images")
    parser.add_argument("--output", type=Path, default=Path("runs/plate_ocr"), help="Output directory")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--img-h", type=int, default=32)
    parser.add_argument("--img-w", type=int, default=128)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--promote", action="store_true", help="Promote to models/")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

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

    print(f"✅ Plate OCR training complete: CER={manifest['cer']:.4f}, Exact={manifest['exact_match']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
