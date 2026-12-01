"""Professional MTMC (Multi-Camera Multi-Target Tracking) for YemenVision.

Pipeline:
1. Per-camera tracking (YOLO + ByteTrack/BoT-SORT) -> tracklets
2. Select best frames per tracklet (size × confidence × sharpness)
3. Giant ReID embedding per tracklet (quality-weighted)
4. Hierarchical association across cameras: appearance + plate + class + topology
5. Global ID assignment with temporal/topological constraints
6. Evaluation: IDF1, MOTA, ID switches (if ground truth available)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


def _quality(crop_bgr: np.ndarray, conf: float) -> float:
    g = cv2.cvtColor(cv2.resize(crop_bgr, (64, 64)), cv2.COLOR_BGR2GRAY)
    sharp = min(1.0, cv2.Laplacian(g, cv2.CV_64F).var() / 120.0)
    h, w = crop_bgr.shape[:2]
    return math.sqrt(h * w) * conf * (0.4 + 0.6 * sharp)


def extract_tracklets(video_path: Path, cam_id: str, detector_path: Path | None,
                      tracker: str = "bytetrack.yaml", conf: float = 0.25,
                      max_frames: int | None = None, clock_offset_s: float = 0.0,
                      max_crops: int = 24) -> list[dict]:
    """Extract tracklets from a single camera video."""
    if YOLO is None:
        raise RuntimeError("ultralytics required for MTMC tracklet extraction")

    det_path = str(detector_path) if detector_path and detector_path.exists() else "yolo11m.pt"
    model = YOLO(det_path)

    tracklets = {}
    frame_index = -1

    for result in model.track(
        source=str(video_path), stream=True, persist=True,
        tracker=tracker, conf=conf, verbose=False, device=0,
    ):
        frame_index += 1
        if max_frames and frame_index >= max_frames:
            break

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue

        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(boxes)
        coords = boxes.xyxy.cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        names = result.names
        frame_bgr = result.orig_img

        for tid, box, conf_val, cls_id in zip(ids, coords, confs, classes):
            if tid < 0:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            crop = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if crop.size == 0:
                continue
            q = _quality(crop, conf_val)
            class_name = str(names.get(cls_id, cls_id))

            if tid not in tracklets:
                tracklets[tid] = {
                    "tid": tid,
                    "cam": cam_id,
                    "class_name": class_name,
                    "boxes": [],
                    "crops": [],
                    "confs": [],
                    "qualities": [],
                    "frames": [],
                    "t_start": frame_index,
                    "t_end": frame_index,
                }

            tr = tracklets[tid]
            tr["boxes"].append((frame_index, x1, y1, x2, y2))
            tr["crops"].append(crop)
            tr["confs"].append(conf_val)
            tr["qualities"].append(q)
            tr["frames"].append(frame_index)
            tr["t_end"] = frame_index

    # Select best frames per tracklet (top-K by quality)
    result_tracklets = []
    for tid, tr in tracklets.items():
        if len(tr["crops"]) == 0:
            continue
        order = np.argsort(tr["qualities"])[::-1][:max_crops]
        best_crops = [tr["crops"][i] for i in order]
        best_confs = [tr["confs"][i] for i in order]
        best_qualities = [tr["qualities"][i] for i in order]

        # Quality-weighted embedding placeholder (computed later with encoder)
        result_tracklets.append({
            "tid": tr["tid"],
            "cam": tr["cam"],
            "class_name": tr["class_name"],
            "boxes": tr["boxes"],
            "n_frames": len(tr["frames"]),
            "t_start": tr["t_start"],
            "t_end": tr["t_end"],
            "avg_conf": float(np.mean(tr["confs"])),
            "avg_quality": float(np.mean(tr["qualities"])),
            "best_crops": best_crops,
            "best_confs": best_confs,
            "best_qualities": best_qualities,
        })

    return result_tracklets


def embed_tracklets(tracklets: list[dict], encoder, device: str = "cuda") -> list[dict]:
    """Compute quality-weighted embedding for each tracklet."""
    from PIL import Image

    for tr in tracklets:
        crops = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in tr["best_crops"]]
        if not crops:
            tr["embedding"] = np.zeros(768, dtype=np.float32)
            continue

        # Extract embeddings (encoder.extract_features returns normalized fused embeddings)
        feats = encoder.extract_features(crops)  # N x D
        weights = np.array(tr["best_qualities"], dtype=np.float32)
        weights = weights / (weights.sum() + 1e-9)

        # Quality-weighted average
        emb = (feats * weights[:, None]).sum(axis=0)
        emb = emb / (np.linalg.norm(emb) + 1e-9)
        tr["embedding"] = emb.astype(np.float32)

    return tracklets


def compute_similarity(tr1: dict, tr2: dict) -> dict[str, float]:
    """Compute multi-modal similarity between two tracklets."""
    sims = {}

    # Appearance (cosine similarity of embeddings)
    if "embedding" in tr1 and "embedding" in tr2:
        e1, e2 = tr1["embedding"], tr2["embedding"]
        sims["appearance"] = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-9))
    else:
        sims["appearance"] = 0.0

    # Class match
    sims["class"] = 1.0 if tr1.get("class_name") == tr2.get("class_name") else 0.0

    # Plate match (if available)
    p1 = tr1.get("plate_text")
    p2 = tr2.get("plate_text")
    if p1 and p2:
        sims["plate"] = 1.0 if p1 == p2 else 0.0
    else:
        sims["plate"] = 0.0

    # Temporal overlap (no overlap = can be different cameras; overlap in same camera = cannot merge)
    t_overlap = max(0, min(tr1["t_end"], tr2["t_end"]) - max(tr1["t_start"], tr2["t_start"]))
    sims["temporal_overlap"] = float(t_overlap)

    return sims


def associate_tracklets(tracklets_by_cam: dict[str, list[dict]],
                        cfg: dict,
                        camera_topology: dict | None = None) -> dict[int, dict]:
    """Hierarchical MTMC association across cameras.

    Returns mapping: local_track_key -> global_id
    """
    # Flatten all tracklets with unique keys
    all_tracklets = []
    for cam, trks in tracklets_by_cam.items():
        for tr in trks:
            tr["_key"] = f"{cam}:{tr['tid']}"
            all_tracklets.append(tr)

    n = len(all_tracklets)
    if n == 0:
        return {}

    # Compute pairwise similarity matrix
    appearance_w = cfg.get("appearance_weight", 0.5)
    plate_w = cfg.get("plate_weight", 0.3)
    class_w = cfg.get("class_weight", 0.15)
    temporal_w = cfg.get("temporal_weight", 0.05)
    assoc_thr = cfg.get("assoc_threshold", 0.45)
    plate_exact_bonus = cfg.get("plate_exact_bonus", 0.35)
    max_gap_s = cfg.get("max_gap_s", 600.0)
    min_tracklet_len = cfg.get("min_tracklet_len", 8)

    # Filter short tracklets
    valid = [i for i, tr in enumerate(all_tracklets) if tr["n_frames"] >= min_tracklet_len]

    # Similarity matrix
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            tr1, tr2 = all_tracklets[i], all_tracklets[j]

            # Same camera with temporal overlap -> cannot merge (different vehicles)
            if tr1["cam"] == tr2["cam"]:
                overlap = max(0, min(tr1["t_end"], tr2["t_end"]) - max(tr1["t_start"], tr2["t_start"]))
                if overlap > 0:
                    S[i, j] = -1.0  # forbidden
                    continue

            sims = compute_similarity(tr1, tr2)
            score = (appearance_w * sims["appearance"] +
                     plate_w * sims["plate"] +
                     class_w * sims["class"])

            # Plate exact match bonus
            if sims["plate"] > 0.9:
                score += plate_exact_bonus

            # Temporal gap penalty
            gap = abs((tr1["t_start"] + tr1["t_end"]) / 2 - (tr2["t_start"] + tr2["t_end"]) / 2)
            if gap > max_gap_s:
                score *= 0.5

            # Camera topology constraint
            if camera_topology:
                cam1, cam2 = tr1["cam"], tr2["cam"]
                if (cam1, cam2) in camera_topology:
                    min_t, max_t = camera_topology[(cam1, cam2)]
                    t_diff = tr2["t_start"] - tr1["t_end"]
                    if not (min_t <= t_diff <= max_t):
                        score *= 0.7

            S[i, j] = S[j, i] = score

    # Greedy agglomerative clustering (simple, robust)
    global_id_counter = 0
    key_to_gid = {}
    used = set()

    # Sort pairs by similarity descending
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if S[i, j] >= assoc_thr:
                pairs.append((S[i, j], i, j))
    pairs.sort(reverse=True, key=lambda x: x[0])

    for score, i, j in pairs:
        if i in used or j in used:
            continue
        if i not in valid or j not in valid:
            continue
        gid = global_id_counter
        global_id_counter += 1
        key_to_gid[all_tracklets[i]["_key"]] = gid
        key_to_gid[all_tracklets[j]["_key"]] = gid
        used.add(i)
        used.add(j)

    # Assign remaining unmatched tracklets to their own global ID
    for i in range(n):
        if i not in used:
            gid = global_id_counter
            global_id_counter += 1
            key_to_gid[all_tracklets[i]["_key"]] = gid

    return key_to_gid


def evaluate_mtmc(predictions: list[dict], ground_truth: list[dict] | None) -> dict[str, float]:
    """Evaluate MTMC: IDF1, MOTA, ID switches if ground truth available."""
    if ground_truth is None:
        return {"status": "NOT_EVALUATED", "reason": "no ground truth"}

    # Simple IDF1 computation
    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=True)

    # Group by frame
    pred_by_frame = {}
    for p in predictions:
        pred_by_frame.setdefault(p["frame"], []).append(p)

    gt_by_frame = {}
    for g in ground_truth:
        gt_by_frame.setdefault(g["frame"], []).append(g)

    all_frames = sorted(set(pred_by_frame) | set(gt_by_frame))
    for f in all_frames:
        preds = pred_by_frame.get(f, [])
        gts = gt_by_frame.get(f, [])

        pred_boxes = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]] for p in preds]) if preds else np.empty((0, 4))
        gt_boxes = np.array([[g["x1"], g["y1"], g["x2"], g["y2"]] for g in gts]) if gts else np.empty((0, 4))

        if len(pred_boxes) and len(gt_boxes):
            # IoU matrix
            iou = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=0.5)
            acc.update(
                [g["global_id"] for g in gts],
                [p["global_id"] for p in preds],
                iou,
            )
        elif len(gts):
            acc.update([g["global_id"] for g in gts], [], np.empty((len(gts), 0)))
        elif len(preds):
            acc.update([], [p["global_id"] for p in preds], np.empty((0, len(preds))))

    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["idf1", "mota", "id_switches", "num_switches"], name="mtmc")
    return {
        "idf1": float(summary["idf1"].iloc[0]) if "idf1" in summary else 0.0,
        "mota": float(summary["mota"].iloc[0]) if "mota" in summary else 0.0,
        "id_switches": int(summary["id_switches"].iloc[0]) if "id_switches" in summary else 0,
    }


def run_mtmc(
    video_dir: Path,
    output_dir: Path,
    detector_path: Path | None,
    encoder,
    cfg: dict,
    camera_topology: dict | None = None,
    max_frames_per_video: int | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(video_dir.glob("*.mp4")) if video_dir.exists() else []
    if not videos:
        return {"status": "NOT_EVALUATED", "reason": "no videos found"}

    all_tracklets = {}
    for v in videos:
        cam = v.stem
        print(f"🎬 Processing {cam}: {v.name} ({v.stat().st_size / (1024**3):.2f} GB)")
        trks = extract_tracklets(
            v, cam, detector_path,
            tracker=cfg.get("tracker", "bytetrack.yaml"),
            conf=cfg.get("det_conf", 0.25),
            max_frames=max_frames_per_video,
            clock_offset_s=cfg.get("cam_clock_offsets", {}).get(cam, 0.0),
            max_crops=cfg.get("max_crops_per_tracklet", 24),
        )
        print(f"   {len(trks)} tracklets extracted")
        all_tracklets[cam] = trks

    # Embed tracklets
    print("🔄 Computing ReID embeddings for all tracklets...")
    for cam in all_tracklets:
        all_tracklets[cam] = embed_tracklets(all_tracklets[cam], encoder, device=cfg.get("device", "cuda"))

    # Associate
    print("🔗 Running MTMC association...")
    key_to_gid = associate_tracklets(all_tracklets, cfg, camera_topology)

    # Build results
    results = []
    for cam, trks in all_tracklets.items():
        for tr in trks:
            gid = key_to_gid.get(tr["_key"], -1)
            results.append({
                "global_id": gid,
                "cam": cam,
                "local_tid": tr["tid"],
                "class_name": tr["class_name"],
                "t_start": tr["t_start"],
                "t_end": tr["t_end"],
                "n_frames": tr["n_frames"],
                "avg_conf": tr["avg_conf"],
                "avg_quality": tr["avg_quality"],
            })

    # Save
    manifest = {
        "run_id": run_id,
        "n_cameras": len(videos),
        "n_tracklets": len(results),
        "n_global_ids": len(set(r["global_id"] for r in results)),
        "cfg": cfg,
        "camera_topology": camera_topology or {},
        "results": results,
        "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    }
    (run_dir / "mtmc_results.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"✅ MTMC complete: {len(results)} tracklets -> {manifest['n_global_ids']} global IDs")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Run YemenVision MTMC pipeline")
    parser.add_argument("--videos", type=Path, required=True, help="Directory with <cam_id>.mp4 videos")
    parser.add_argument("--output", type=Path, default=Path("runs/mtmc"), help="Output directory")
    parser.add_argument("--detector", type=Path, default=None, help="Path to detector weights (.pt)")
    parser.add_argument("--tier", type=str, default="XL", choices=["S", "L", "XL", "XXL"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--assoc-threshold", type=float, default=0.45)
    parser.add_argument("--appearance-weight", type=float, default=0.5)
    parser.add_argument("--plate-weight", type=float, default=0.3)
    parser.add_argument("--class-weight", type=float, default=0.15)
    parser.add_argument("--plate-exact-bonus", type=float, default=0.35)
    parser.add_argument("--max-gap-s", type=float, default=600.0)
    parser.add_argument("--min-tracklet-len", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames per video (for testing)")
    parser.add_argument("--gt", type=Path, default=None, help="Ground truth for evaluation (MOT format)")
    args = parser.parse_args()

    # Build giant encoder for embeddings
    BACKBONES_BY_TIER = {
        "S": [{"id": "dinov2_vitl14", "kind": "dinov2", "res": 224, "dim": 1024}],
        "XL": [
            {"id": "dinov2_vitg14", "kind": "dinov2", "res": 224, "dim": 1536},
            {"id": "ViT-bigG-14|laion2b_s39b_b160k", "kind": "openclip", "res": 224, "dim": 1280},
        ],
    }
    backbones = BACKBONES_BY_TIER.get(args.tier, BACKBONES_BY_TIER["XL"])

    # Lazy import encoder
    from train_giant_reid import GiantReIDEncoder
    encoder = GiantReIDEncoder(
        backbones=backbones,
        embed_dim=768,
        n_ids=100,
        fp16=True,
        device=args.device,
    )

    cfg = {
        "tracker": "bytetrack.yaml",
        "det_conf": 0.25,
        "appearance_weight": args.appearance_weight,
        "plate_weight": args.plate_weight,
        "class_weight": args.class_weight,
        "plate_exact_bonus": args.plate_exact_bonus,
        "assoc_threshold": args.assoc_threshold,
        "max_gap_s": args.max_gap_s,
        "min_tracklet_len": args.min_tracklet_len,
        "max_crops_per_tracklet": 24,
        "device": args.device,
        "cam_clock_offsets": {},
    }

    manifest = run_mtmc(
        video_dir=args.videos,
        output_dir=args.output,
        detector_path=args.detector,
        encoder=encoder,
        cfg=cfg,
        max_frames_per_video=args.max_frames,
    )

    # Evaluation if GT provided
    if args.gt and args.gt.exists():
        # Parse GT (simplified MOT format: frame,id,x,y,w,h)
        gt = []
        for gt_file in sorted(args.gt.glob("*.txt")):
            cam = gt_file.stem
            with gt_file.open() as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) >= 6:
                        gt.append({
                            "frame": int(float(parts[0])),
                            "global_id": int(float(parts[1])),
                            "x1": float(parts[2]),
                            "y1": float(parts[3]),
                            "x2": float(parts[2]) + float(parts[4]),
                            "y2": float(parts[3]) + float(parts[5]),
                            "cam": cam,
                        })
        eval_metrics = evaluate_mtmc(manifest["results"], gt)
        manifest["evaluation"] = eval_metrics
        print(f"📊 MTMC Evaluation: IDF1={eval_metrics.get('idf1', 0):.4f}, "
              f"MOTA={eval_metrics.get('mota', 0):.4f}, ID Switches={eval_metrics.get('id_switches', 0)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
