"""YemenVision — خط الإنتاج: تدريب الكاشفات (Ultralytics)، وسم تلقائي من فيديوهاتك، وقت التشغيل (كشف+تتبع+ReID+فئات+لوحات+ربط)، التصدير."""
from __future__ import annotations
import os, re, sys, json, math, time, shutil, heapq, random, collections, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from yv_core import status, save_json, load_json, sha256_file
from yv_logic import (normalize_ar, parse_plate, hash_plate, vote_plate, associate_tracklets, quality_weighted_mean, unify_class, plate_search,
                      search_by_embedding, EXCLUDED_PERSON_NAMES, UNIFIED_DET_CLASSES)

# ============================================================ كاشفات YOLO
def det_weights_for(tier, cfg):
    return cfg['detector_by_tier'].get(tier, cfg['detector_by_tier']['S'])

def train_yolo(data_yaml, weights, project, name, hours, imgsz, epochs, batch, devices, workers, cache, sync_dir=None, patience=25, seed=0, extra=None, log=print):
    """تدريب/استئناف كاشف. `time=hours` يجعل Ultralytics يضبط جدول التعلّم ليتّسع في الميزانية الزمنية. يُنسخ last/best إلى sync_dir كل 3 epochs."""
    from ultralytics import YOLO
    project = Path(project); wdir = project / name / 'weights'; last = wdir / 'last.pt'
    state_file = project / name / 'complete.flag'
    if state_file.exists(): return {'status': 'already_complete', 'best': str(wdir / 'best.pt')}
    if not last.is_file() and sync_dir and (Path(sync_dir) / 'last.pt').is_file():     # جلسة جديدة: استرجع من التخزين الدائم
        wdir.mkdir(parents=True, exist_ok=True); shutil.copy2(Path(sync_dir) / 'last.pt', last)
        if (Path(sync_dir) / 'best.pt').is_file(): shutil.copy2(Path(sync_dir) / 'best.pt', wdir / 'best.pt')
    counter = {'n': 0}
    def _sync(trainer):
        counter['n'] += 1
        if sync_dir and counter['n'] % 3 == 0:
            Path(sync_dir).mkdir(parents=True, exist_ok=True)
            for f in ('last.pt', 'best.pt'):
                if (wdir / f).is_file(): shutil.copy2(wdir / f, Path(sync_dir) / f)
    t0 = time.time()
    if last.is_file():
        log(f'⏯️ استئناف {name} من {last}'); m = YOLO(str(last)); m.add_callback('on_fit_epoch_end', _sync); m.train(resume=True)
    else:
        m = YOLO(weights); m.add_callback('on_fit_epoch_end', _sync)
        args = dict(data=str(data_yaml), epochs=epochs, time=hours if hours else None, imgsz=imgsz, batch=batch, device=devices, workers=workers, cache=cache, project=str(project), name=name, exist_ok=True,
                    seed=seed, patience=patience, cos_lr=True, close_mosaic=10, amp=True, plots=False, deterministic=False, optimizer='AdamW', lr0=0.0008, weight_decay=0.0005, warmup_epochs=2.0,
                    mosaic=1.0, mixup=0.1, scale=0.6, degrees=3.0, fliplr=0.5, hsv_h=0.02, hsv_s=0.6, hsv_v=0.4, save_period=-1, verbose=False)
        if not args['time']: args.pop('time')
        args.update(extra or {}); m.train(**args)
    best = wdir / 'best.pt'
    if sync_dir:
        Path(sync_dir).mkdir(parents=True, exist_ok=True)
        for f in ('last.pt', 'best.pt'):
            if (wdir / f).is_file(): shutil.copy2(wdir / f, Path(sync_dir) / f)
    ran_h = (time.time() - t0) / 3600
    state_file.write_text('ok')     # وصلنا هنا دون استثناء = انتهى (time= أو patience أو epochs)
    return {'status': 'trained', 'best': str(best if best.is_file() else last), 'hours': ran_h}

def eval_yolo(weights, data_yaml, imgsz, split='val', devices=0, conf=0.001):
    from ultralytics import YOLO
    m = YOLO(str(weights)); r = m.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=16, conf=conf, iou=0.6, device=devices, plots=False, verbose=False)
    names = m.names; per = {}
    try:
        for i, c in enumerate(r.box.ap_class_index): per[names[int(c)]] = {'AP50': float(r.box.ap50[i]), 'AP50-95': float(r.box.all_ap[i].mean())}
    except Exception: pass
    return {'split': split, 'mAP50': float(r.box.map50), 'mAP50-95': float(r.box.map), 'precision': float(r.box.mp), 'recall': float(r.box.mr), 'per_class': per}

# ============================================================ وسم تلقائي من فيديوهاتك (معلّم عملاق → بيانات تدريب)
def extract_frames(video, out_dir, every_s=1.0, max_frames=None, min_blur=40.0):
    import cv2
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; step = max(1, int(round(fps * every_s))); out = []; i = 0
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    while True:
        ok, fr = cap.read()
        if not ok: break
        if i % step == 0:
            if cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() >= min_blur:
                p = Path(out_dir) / f'{Path(video).stem}_{i:07d}.jpg'; cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 92]); out.append(p)
                if max_frames and len(out) >= max_frames: break
        i += 1
    cap.release(); return out

def pseudo_label(teacher_weights, frames, out_images, out_labels, conf_hi=0.55, conf_lo=0.25, imgsz=1280, devices=0, split='train', tag='pl'):
    """يحتفظ فقط بالإطارات التي لا فيها كشف غامض (بين conf_lo وconf_hi). يستبعد الأشخاص دائمًا. المخرجات للتدريب فقط — لا تُستخدم للتقييم."""
    from ultralytics import YOLO
    from yv_data import link_or_copy, _write_yolo
    m = YOLO(str(teacher_weights)); names = m.names; keep_ids = [i for i, n in names.items() if unify_class(n) is not None or str(n) in UNIFIED_DET_CLASSES]
    kept = []
    for i in range(0, len(frames), 16):
        batch = [str(p) for p in frames[i:i + 16]]
        for p, r in zip(batch, m.predict(batch, imgsz=imgsz, conf=conf_lo, classes=keep_ids, device=devices, verbose=False)):
            b = r.boxes
            if b is None or len(b) == 0: continue
            confs = b.conf.cpu().numpy()
            if ((confs < conf_hi) & (confs >= conf_lo)).any(): continue
            rows = []
            for (cx, cy, w, h), c in zip(b.xywhn.cpu().numpy(), b.cls.int().cpu().tolist()):
                u = unify_class(names[c]) or (names[c] if names[c] in UNIFIED_DET_CLASSES else None)
                if u: rows.append((UNIFIED_DET_CLASSES.index(u), float(cx), float(cy), float(w), float(h)))
            if not rows: continue
            name = f'{tag}_{Path(p).stem}.jpg'; link_or_copy(p, Path(out_images) / split / name); _write_yolo(Path(out_labels) / split / (Path(name).stem + '.txt'), rows); kept.append(str(Path(out_images) / split / name))
    return kept

# ============================================================ قص مضبوط للكشف على الإطارات الكبيرة (بديل SAHI)
def predict_tiled(model, img_bgr, tile=1280, overlap=0.25, conf=0.25, imgsz=1280, classes=None, device=0):
    import torch, torchvision
    H, W = img_bgr.shape[:2]
    if max(H, W) <= tile * 1.3:
        r = model.predict(img_bgr, conf=conf, imgsz=imgsz, classes=classes, device=device, verbose=False)[0]; return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
    stride = int(tile * (1 - overlap)); B, S, C = [], [], []
    for y in list(range(0, max(1, H - tile), stride)) + [max(0, H - tile)]:
        for x in list(range(0, max(1, W - tile), stride)) + [max(0, W - tile)]:
            r = model.predict(img_bgr[y:y + tile, x:x + tile], conf=conf, imgsz=imgsz, classes=classes, device=device, verbose=False)[0]
            if len(r.boxes): b = r.boxes.xyxy.cpu().numpy(); b[:, [0, 2]] += x; b[:, [1, 3]] += y; B.append(b); S.append(r.boxes.conf.cpu().numpy()); C.append(r.boxes.cls.cpu().numpy().astype(int))
    if not B: return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    keep = torchvision.ops.batched_nms(torch.from_numpy(B).float(), torch.from_numpy(S).float(), torch.from_numpy(C), 0.55).numpy(); return B[keep], S[keep], C[keep]

# ============================================================ وقت التشغيل
class AuditLog:
    """سجل تدقيق: كل بحث/استعلام عن مركبة أو لوحة يُسجَّل (من، متى، ماذا). يلزم لأي استخدام أمني مسؤول."""
    def __init__(self, path): self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
    def log(self, user, action, **kw):
        with open(self.path, 'a', encoding='utf-8') as f: f.write(json.dumps({'ts': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'user': user, 'action': action, **kw}, ensure_ascii=False) + '\n')

def _quality(crop_bgr, conf):
    import cv2
    g = cv2.cvtColor(cv2.resize(crop_bgr, (64, 64)), cv2.COLOR_BGR2GRAY); sharp = min(1.0, cv2.Laplacian(g, cv2.CV_64F).var() / 120.0)
    h, w = crop_bgr.shape[:2]; return math.sqrt(h * w) * conf * (0.4 + 0.6 * sharp)

class YemenVisionRuntime:
    """النظام المتكامل. يُحمَّل من مجلد النموذج النهائي. لا يعالج الأشخاص إطلاقًا: تُمرَّر فئات المركبات فقط إلى الكاشف."""
    def __init__(self, model_dir, device=None, user='operator', audit_path=None):
        import torch
        from yv_models import load_reid, FrozenEncoder, ClsHead, PlateReader, make_tfms
        from ultralytics import YOLO
        self.dir = Path(model_dir); self.cfg = load_json(self.dir / 'config.json', {}); self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu'); self.user = user
        self.audit = AuditLog(audit_path or self.dir / 'audit_log.jsonl'); self.P = self.cfg.get('privacy', {'hash_plates': True, 'store_raw_plate': False, 'salt': 'CHANGE-ME'})
        dp = self.dir / 'detector.pt'; self.det = YOLO(str(dp) if dp.is_file() else self.cfg.get('fallback_detector', 'yolo11m.pt')); self.det_names = self.det.names
        self.veh_ids = [i for i, n in self.det_names.items() if str(n).lower() not in EXCLUDED_PERSON_NAMES and (unify_class(n) is not None or str(n) in UNIFIED_DET_CLASSES)]
        self.reid = []
        for e in self.cfg.get('reid', []):
            m = load_reid(e['meta'], self.dir / e['file'], self.device); self.reid.append((m, make_tfms(e['meta']['res'], tuple(e['meta']['mean']), tuple(e['meta']['std']), False)))
        self.cls = self._load_head('vehicle_cls.pt', FrozenEncoder, ClsHead)
        self.vtype = self._load_head('vehicle_type_cls.pt', FrozenEncoder, ClsHead, share_enc=self.cls)
        self.mm = self._load_head('make_model_cls.pt', FrozenEncoder, ClsHead, share_enc=self.cls or self.vtype)
        self.plate_det = YOLO(str(self.dir / 'plate_detector.pt')) if (self.dir / 'plate_detector.pt').is_file() else None
        self.plate_reader = PlateReader(self.dir / 'plate_ocr.pt', self.device) if (self.dir / 'plate_ocr.pt').is_file() else None
        self.mt = self.cfg.get('mtmc', {'w_app': 0.55, 'w_plate': 0.30, 'w_cls': 0.15, 'assoc_thr': 0.42, 'plate_exact_bonus': 0.35, 'min_tracklet_len': 8, 'max_gap_s_default': 600.0, 'tracker': 'botsort.yaml', 'det_conf': 0.25, 'det_imgsz': 960})
    def _load_head(self, fname, FrozenEncoder, ClsHead, share_enc=None):
        import torch
        f = self.dir / fname
        if not f.is_file(): return None
        ck = torch.load(f, map_location='cpu', weights_only=False); h = ClsHead(ck['dim'], len(ck['classes']), len(ck['coarse_names'])); h.load_state_dict(ck['state'])
        same = share_enc is not None and share_enc['encoder_specs'] == ck['encoder_specs']
        return {**ck, 'head': h.to(self.device).eval(), 'enc': share_enc['enc'] if same else FrozenEncoder(ck['encoder_specs'], self.device)}
    # ---------- مكوّنات
    def embed(self, pils):
        import torch, torch.nn.functional as F
        if not self.reid: return None
        outs = []
        for m, tf in self.reid:
            x = torch.stack([tf(im) for im in pils]).to(self.device)
            with torch.no_grad(): e = m.embed(x); e = F.normalize(e + m.embed(torch.flip(x, dims=[3])), dim=1)
            outs.append(e.float().cpu().numpy())
        e = np.concatenate(outs, 1) / math.sqrt(len(outs)); return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    def _classify(self, H, pils):
        import torch, torch.nn.functional as F
        if H is None: return None
        f = torch.from_numpy(H['enc'].encode(pils)).to(self.device).float()
        with torch.no_grad(): p = F.softmax(H['head'](f)[0] / H['temperature'], 1).mean(0).cpu().numpy()
        k = int(p.argmax()); ans = p[k] >= H['reject_threshold']; name = H['classes'][k]
        return {'fine': name if ans else 'unknown', 'coarse': H['coarse_of'].get(name) if ans else None, 'conf': float(p[k]), 'top3': [(H['classes'][i], float(p[i])) for i in np.argsort(-p)[:3]]}
    def classify(self, pils): return self._classify(self.cls, pils) or self._classify(self.vtype, pils)   # الفئة الدقيقة اليمنية إن وُجدت وإلا النوع العام
    def make_model(self, pils): return self._classify(self.mm, pils)
    def read_plates(self, pils, max_n=8):
        if self.plate_det is None or self.plate_reader is None: return {'vote': {'text': '', 'conf': 0.0, 'n': 0}, 'parsed': None}
        reads = []
        for im in pils[:max_n]:
            r = self.plate_det.predict(np.asarray(im.convert('RGB')), conf=0.25, imgsz=640, device=self.device if self.device != 'cuda' else 0, verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0: continue
            b = r.boxes.xyxy.cpu().numpy()[int(r.boxes.conf.cpu().numpy().argmax())]; W, H = im.size; mw, mh = (b[2] - b[0]) * 0.08, (b[3] - b[1]) * 0.12
            crop = im.crop((max(0, b[0] - mw), max(0, b[1] - mh), min(W, b[2] + mw), min(H, b[3] + mh)))
            if crop.size[0] >= 12 and crop.size[1] >= 6: reads += self.plate_reader.read([crop])
        v = vote_plate(reads); return {'vote': v, 'parsed': parse_plate(v['text'], self.cfg.get('governorates', ())) if v['text'] else None}
    # ---------- فيديو
    def extract_tracklets(self, video, cam, clock_offset=0.0, max_frames=None, stride=1, max_crops=24):
        import cv2
        from PIL import Image
        cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; cap.release(); tr = {}; fi = -1; mt = self.mt
        for r in self.det.track(source=str(video), stream=True, persist=True, tracker=mt['tracker'], conf=mt['det_conf'], imgsz=mt['det_imgsz'], classes=self.veh_ids, vid_stride=stride, verbose=False, device=0 if self.device == 'cuda' else 'cpu'):
            fi += 1
            if max_frames and fi >= max_frames: break
            if r.boxes is None or r.boxes.id is None: continue
            img = r.orig_img
            for b, tid, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist(), r.boxes.conf.cpu().numpy(), r.boxes.cls.int().cpu().tolist()):
                x1, y1, x2, y2 = [int(v) for v in b]; x1, y1 = max(0, x1), max(0, y1)
                if x2 - x1 < 32 or y2 - y1 < 32: continue
                t = tr.setdefault(tid, {'cam': cam, 'tid': int(tid), 'f0': fi, 'f1': fi, 'boxes': [], 'crops': [], 'det_cls': collections.Counter()})
                t['f1'] = fi; t['boxes'].append((fi * stride, x1, y1, x2, y2)); t['det_cls'][str(r.names.get(k, k))] += 1
                if fi % 2 == 0:
                    crop = img[y1:y2, x1:x2]
                    if crop.size == 0: continue
                    q = _quality(crop, float(c)); item = (q, fi, Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                    if len(t['crops']) < max_crops: heapq.heappush(t['crops'], item)
                    elif q > t['crops'][0][0]: heapq.heapreplace(t['crops'], item)
        out = []
        for t in tr.values():
            if len(t['boxes']) < mt['min_tracklet_len'] or not t['crops']: continue
            t['t0'], t['t1'], t['fps'] = clock_offset + t['f0'] * stride / fps, clock_offset + t['f1'] * stride / fps, fps; out.append(t)
        return out
    def summarize(self, t):
        items = sorted(t['crops'], key=lambda c: -c[0]); pils = [c[2] for c in items]; quals = [c[0] for c in items]
        E = self.embed(pils); s = {'cam': t['cam'], 'tid': t['tid'], 't0': t['t0'], 't1': t['t1'], 'n_frames': len(t['boxes']), 'det_cls': t['det_cls'].most_common(1)[0][0], 'boxes': t['boxes'], 'best_crop': pils[0]}
        s['emb'] = quality_weighted_mean(E, quals) if E is not None else np.zeros(8, np.float32)
        c = self.classify(pils[:12]);
        if c: s.update({'fine': c['fine'], 'coarse': c['coarse'], 'cls_conf': c['conf'], 'top3': c['top3']})
        mm = self.make_model(pils[:12])
        if mm: s.update({'make_model': mm['fine'], 'make_model_conf': mm['conf']})
        pa = self.read_plates(pils)
        if pa['vote']['text']: s.update({'plate': pa['vote']['text'], 'plate_conf': pa['vote']['conf'], 'plate_info': pa['parsed']})
        return s
    def run(self, videos, out_dir, clock_offsets=None, topology=None, max_frames=None, stride=1):
        import pandas as pd
        out_dir = Path(out_dir); gal = out_dir / 'gallery'; gal.mkdir(parents=True, exist_ok=True); summaries = []
        for v in videos:
            cam = Path(v).stem; t0 = time.time(); raw = self.extract_tracklets(v, cam, (clock_offsets or {}).get(cam, 0.0), max_frames, stride)
            sm = [self.summarize(t) for t in raw]; summaries += sm; status('ok', f'{cam}: {len(sm)} مسار ({time.time()-t0:.0f}s)')
        topo = {tuple(k): tuple(v) for k, v in (topology or {}).items()}; labels = associate_tracklets(summaries, self.mt, topo); rows = []
        for s, g in zip(summaries, labels):
            pl = s.get('plate')
            rows.append({'global_id': g, 'cam': s['cam'], 'track_id': s['tid'], 't0': round(s['t0'], 2), 't1': round(s['t1'], 2), 'frames': s['n_frames'], 'vehicle_class': s.get('fine'), 'class_conf': s.get('cls_conf'), 'make_model': s.get('make_model'), 'make_model_conf': s.get('make_model_conf'), 'detector_class': s['det_cls'],
                         'plate_hash': hash_plate(pl, self.P['salt']) if (pl and self.P.get('hash_plates', True)) else None, 'plate_text': pl if (pl and self.P.get('store_raw_plate', False)) else None, 'plate_conf': s.get('plate_conf'), 'governorate': (s.get('plate_info') or {}).get('governorate')})
            s['best_crop'].save(gal / f'g{g:05d}_{s["cam"]}_{s["tid"]}.jpg')
        df = pd.DataFrame(rows).sort_values(['global_id', 't0']) if rows else pd.DataFrame(); df.to_csv(out_dir / 'global_tracks.csv', index=False, encoding='utf-8-sig')
        self._last = summaries; self._labels = labels; return df, summaries, labels
    # ---------- بحث (مُدقَّق)
    def find_by_plate(self, query, summaries=None, max_edits=1):
        self.audit.log(self.user, 'plate_search', query_hash=hash_plate(query, self.P['salt']))
        recs = [{'plate': s.get('plate'), 'cam': s['cam'], 'tid': s['tid'], 't0': s['t0'], 'global_id': g} for s, g in zip(summaries or self._last, self._labels)]; return plate_search(query, recs, max_edits)
    def find_similar(self, pil, summaries=None, topk=10):
        self.audit.log(self.user, 'visual_search'); e = self.embed([pil])[0]; S = summaries or self._last
        return [{'cam': S[i]['cam'], 'tid': S[i]['tid'], 't0': S[i]['t0'], 'score': sc, 'global_id': self._labels[i]} for i, sc in search_by_embedding(e, [s['emb'] for s in S], topk)]

# ============================================================ التصدير
def export_final(final_dir, files, config, gates, extra_py=()):
    """يكتب النموذج النهائي: أوزان + config.json + manifest بـ SHA256 + بطاقة نموذج + الشيفرة المستقلة."""
    final_dir = Path(final_dir); final_dir.mkdir(parents=True, exist_ok=True); man = {'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'), 'files': {}, 'gates': gates}
    for dst, src in files.items():
        if src and Path(src).is_file(): shutil.copy2(src, final_dir / dst)
    code = final_dir / 'yemenvision'; code.mkdir(exist_ok=True)
    for p in extra_py: shutil.copy2(p, code / Path(p).name)
    save_json(final_dir / 'config.json', config)
    for f in sorted(final_dir.rglob('*')):
        if f.is_file() and f.name != 'manifest.json': man['files'][str(f.relative_to(final_dir))] = {'sha256': sha256_file(f), 'bytes': f.stat().st_size}
    save_json(final_dir / 'manifest.json', man); return man
