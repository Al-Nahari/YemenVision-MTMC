"""Export the usable YemenVision PyTorch models to ONNX for the Android app.

Outputs (all under android/app/src/main/assets/models/):
  vehicle_detector.onnx   - 21-class YOLO11m production vehicle detector
  vehicle_detector_light.onnx - 9-class YOLO11n lightweight detector
  plate_detector.onnx     - license-plate YOLO detector
  plate_ocr.onnx          - CRNN-CTC plate OCR
  models.json             - class names, charset, input sizes and thresholds

The script uses the legacy TorchScript ONNX exporter (dynamo=False) because the
offline Python environment does not include onnxscript.  Ultralytics already
selects that exporter for torch >= 2.4.

Run from the repository root:
    python tools/export_android_models.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# Prevent Ultralytics from trying to pip-install anything at export time.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_VERBOSE", "false")

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from ultralytics import YOLO  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "android" / "app" / "src" / "main" / "assets" / "models"

ARABIC_LABELS = {
    # 21-class production detector
    "ambulance": "إسعاف",
    "army vehicle": "مركبة عسكرية",
    "auto rickshaw": "توك توك",
    "bicycle": "دراجة هوائية",
    "bus": "حافلة",
    "car": "سيارة",
    "garbagevan": "شاحنة قمامة",
    "human hauler": "حافلة صغيرة",
    "minibus": "ميني باص",
    "minivan": "ميني فان",
    "motorbike": "دراجة نارية",
    "pickup": "بيك أب",
    "policecar": "سيارة شرطة",
    "rickshaw": "ريكشا",
    "scooter": "سكوتر",
    "suv": "سيارة دفع رباعي",
    "taxi": "تاكسي",
    "three wheelers -CNG-": "توك توك (CNG)",
    "truck": "شاحنة",
    "van": "فان",
    "wheelbarrow": "عربة يد",
    # 9-class lightweight detector
    "motorcycle": "دراجة نارية",
    "three_wheeler": "توك توك",
    # plate detector
    "license_plate": "لوحة مركبة",
}


class CRNN(nn.Module):
    """Exact copy of the architecture used to train models/plate_ocr.pt."""

    def __init__(self, nc: int) -> None:
        super().__init__()

        def blk(i: int, o: int, pool) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(i, o, 3, 1, 1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(True),
                *([nn.MaxPool2d(pool)] if pool else []),
            )

        self.cnn = nn.Sequential(
            blk(3, 64, (2, 2)),
            blk(64, 128, (2, 2)),
            blk(128, 256, None),
            blk(256, 256, (2, 1)),
            blk(256, 384, None),
            blk(384, 384, (2, 1)),
        )
        self.rnn = nn.LSTM(384, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(512, nc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).mean(2).permute(0, 2, 1)
        o, _ = self.rnn(f)
        return self.fc(o)


def export_yolo(weights: Path, output: Path, imgsz: int = 640) -> dict:
    print(f"\n[YOLO] exporting {weights.name} -> {output.name} ({imgsz}px)")
    model = YOLO(str(weights))
    names = model.names
    if isinstance(names, dict):
        classes = [names[i] for i in range(len(names))]
    else:
        classes = list(names)

    with tempfile.TemporaryDirectory(prefix="yv_onnx_") as tmp:
        exported = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=17,
            simplify=False,
            dynamic=False,
            device="cpu",
            half=False,
            int8=False,
            batch=1,
            project=tmp,
            name="export",
            exist_ok=True,
            verbose=False,
        )
        exported_path = Path(exported)
        if not exported_path.exists():
            raise RuntimeError(f"Ultralytics did not produce {exported_path}")
        shutil.copy2(exported_path, output)

    onnx.checker.check_model(str(output))
    print(f"[YOLO] {output.name}: {output.stat().st_size / 1e6:.1f} MB, {len(classes)} classes")

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    dummy = np.random.default_rng(0).random((1, 3, imgsz, imgsz), dtype=np.float32)
    result = session.run(None, {session.get_inputs()[0].name: dummy})[0]
    print(f"[YOLO] ORT output shape: {result.shape}, finite={np.isfinite(result).all()}")
    expected = 4 + len(classes)
    if result.shape[0] != 1 or result.shape[1] != expected:
        raise RuntimeError(f"Unexpected YOLO output shape {result.shape}, expected [1,{expected},N]")

    return {
        "file": output.name,
        "inputSize": imgsz,
        "classes": classes,
        "numClasses": len(classes),
    }


def export_ocr(output: Path) -> dict:
    print(f"\n[OCR] exporting plate_ocr.pt -> {output.name}")
    ckpt = torch.load(MODELS_DIR / "plate_ocr.pt", map_location="cpu", weights_only=False)
    charset = list(ckpt["charset"])
    height, width = int(ckpt["H"]), int(ckpt["W"])
    net = CRNN(len(charset))
    net.load_state_dict(ckpt["state"])
    net.eval()

    dummy = torch.randn(1, 3, height, width)
    with torch.no_grad():
        torch_out = net(dummy).numpy()

    torch.onnx.export(
        net,
        dummy,
        str(output),
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )

    onnx.checker.check_model(str(output))
    print(f"[OCR] {output.name}: {output.stat().st_size / 1e6:.1f} MB, charset={len(charset)}")

    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.abs(torch_out - ort_out).max())
    print(f"[OCR] ORT output shape: {ort_out.shape}, max |torch-ort| = {max_diff:.6f}")
    if max_diff > 1e-3:
        raise RuntimeError(f"OCR export mismatch: {max_diff}")

    return {
        "file": output.name,
        "height": height,
        "width": width,
        "charset": charset,
        "blankIndex": 0,
    }


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    vehicle = export_yolo(MODELS_DIR / "detector_best.pt", ASSETS_DIR / "vehicle_detector.onnx")
    light = export_yolo(MODELS_DIR / "detector.pt", ASSETS_DIR / "vehicle_detector_light.onnx")
    plate = export_yolo(MODELS_DIR / "plate_detector.pt", ASSETS_DIR / "plate_detector.onnx")
    ocr = export_ocr(ASSETS_DIR / "plate_ocr.onnx")

    metadata = {
        "schemaVersion": 1,
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "vehicleDetector": {
            **vehicle,
            "confThreshold": 0.25,
            "iouThreshold": 0.45,
            "maxDetections": 50,
        },
        "vehicleDetectorLight": {
            **light,
            "confThreshold": 0.25,
            "iouThreshold": 0.45,
            "maxDetections": 50,
        },
        "plateDetector": {
            **plate,
            "confThreshold": 0.25,
            "iouThreshold": 0.45,
            "maxDetections": 20,
        },
        "plateOcr": ocr,
        "arabicLabels": ARABIC_LABELS,
    }
    meta_path = ASSETS_DIR / "models.json"
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[meta] wrote {meta_path}")

    print("\nDone. Android assets:")
    for path in sorted(ASSETS_DIR.iterdir()):
        print(f"  {path.name:32s} {path.stat().st_size / 1e6:7.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
