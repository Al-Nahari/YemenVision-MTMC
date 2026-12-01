"""YemenVision — مركز البيانات: سجل المصادر، تنزيل قابل للاستئناف، اكتشاف، تحويل إلى صيغ موحّدة، فحص سلامة."""
from __future__ import annotations
import os, re, sys, json, csv, math, time, shutil, random, hashlib, subprocess, zipfile, tarfile, collections, threading
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from yv_core import status, save_json, load_json, md5_file, IMG_EXT, list_images, free_gb
from yv_logic import unify_class, UNIFIED_DET_CLASSES, hamming_groups, split_identities

# ============================================================ سجل المصادر (مُتحقَّق منها فقط)
# default=True: يُنزَّل تلقائيًا. المصادر غير المؤكدة لا تُكتب هنا؛ تُكتشف وقت التشغيل عبر discover_sources().
REGISTRY = {
 'coco_vehicles': dict(task='detection', via='coco', default=True, max_images=20000, license='CC BY 4.0 (التسميات) — صور Flickr بتراخيص متنوعة',
                       note='صور COCO التي تحوي مركبات فقط (تنزيل انتقائي بدل 18GB كاملة).'),
 'openimages_vehicles': dict(task='detection', via='openimages', default=True, max_images=15000,
                       classes=['Car', 'Bus', 'Truck', 'Van', 'Motorcycle', 'Bicycle', 'Taxi', 'Ambulance'], license='CC BY 4.0 (التسميات)',
                       note='يحتاج حزمة fiftyone (تُثبَّت تلقائيًا).'),
 'openimages_plates': dict(task='plate_det', via='openimages', default=True, max_images=8000, classes=['Vehicle registration plate'], license='CC BY 4.0 (التسميات)',
                       note='لوحات ترخيص من العالم — لتهيئة كاشف اللوحات قبل بياناتك.'),
 'road_vehicles_kaggle': dict(task='detection', via='kaggle', ref='ashfakyeafi/road-vehicle-images-dataset', default=True, license='راجع صفحة المجموعة',
                       note='مركبات جنوب-آسيوية (ريكشا/توك توك/بيك أب…) أقرب لشوارعك من COCO.'),
 'veri776_kaggle': dict(task='reid', via='kaggle', ref='abhyudaya12/veri-vehicle-re-identification-dataset', default=True, license='VeRi-776: بحثي غير تجاري — راجع شروط المصدر',
                       note='بنية: image_train / image_query / image_test.'),
 'ua_detrac_zenodo': dict(task='detection', via='zenodo', record='14030107', default=False, size_gb=11.8, license='UA-DETRAC: بحثي — راجع شروط المصدر الأصلي',
                       note='نسخة Zenodo من طرف ثالث؛ يتحقق الدفتر من md5 الذي يعطيه Zenodo نفسه.'),
 'stanford_cars_hf': dict(task='make_model', via='hf', ref='tanganke/stanford_cars', default=False, license='للأغراض البحثية — راجع المصدر',
                       note='196 ماركة/طراز أمريكية-أوروبية الغلبة؛ تهيئة لرأس الماركة/الطراز.'),
}

SEARCH_KEYWORDS = {
 'detection': ['vehicle detection', 'traffic cars yolo', 'rickshaw vehicle detection', 'pickup truck minibus detection'],
 'reid': ['vehicle re-identification', 'veri-wild', 'vehicleid', 'cityflow reid'],
 'make_model': ['vehicle make model', 'car model recognition', 'vmmrdb', 'compcars'],
 'plate': ['license plate arabic', 'license plate detection', 'number plate ocr', 'plate recognition'],
}

# ============================================================ تنزيل
def _have(cmd): return shutil.which(cmd) is not None

def download_file(url, dest, expected_md5=None, retries=5, headers=None):
    """تنزيل قابل للاستئناف: aria2c إن وُجد (اتصالات متعددة) وإلا requests مع Range."""
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_md5 is None or md5_file(dest) == expected_md5): return dest
    for attempt in range(1, retries + 1):
        try:
            if _have('aria2c'):
                cmd = ['aria2c', '-x', '8', '-s', '8', '-k', '4M', '-c', '--auto-file-renaming=false', '--allow-overwrite=true', '-d', str(dest.parent), '-o', dest.name, '--console-log-level=error', '--summary-interval=0']
                for k, v in (headers or {}).items(): cmd += ['--header', f'{k}: {v}']
                r = subprocess.run(cmd + [url], capture_output=True, text=True)
                if r.returncode != 0: raise RuntimeError(r.stderr[-200:])
            else:
                import requests
                tmp = dest.with_name(dest.name + '.part'); pos = tmp.stat().st_size if tmp.exists() else 0
                h = dict(headers or {}); 
                if pos: h['Range'] = f'bytes={pos}-'
                with requests.get(url, stream=True, headers=h, timeout=60) as r:
                    if r.status_code == 416: os.replace(tmp, dest)
                    else:
                        r.raise_for_status(); mode = 'ab' if (pos and r.status_code == 206) else 'wb'
                        with open(tmp, mode) as f:
                            for chunk in r.iter_content(8 << 20):
                                if chunk: f.write(chunk)
                        os.replace(tmp, dest)
            if expected_md5 and md5_file(dest) != expected_md5: raise RuntimeError('md5 mismatch')
            return dest
        except Exception as e:
            status('warn', f'محاولة {attempt}/{retries} فشلت لـ {dest.name}: {str(e)[:120]}'); time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f'فشل تنزيل {url}')

def extract_archive(path, out):
    path, out = Path(path), Path(out); out.mkdir(parents=True, exist_ok=True)
    marker = out / f'.extracted_{path.name}'
    if marker.exists(): return out
    n = path.name.lower()
    if n.endswith('.zip'):
        if _have('unzip'): subprocess.run(['unzip', '-q', '-o', str(path), '-d', str(out)], check=False)
        else:
            with zipfile.ZipFile(path) as z: z.extractall(out)
    elif n.endswith(('.tar', '.tar.gz', '.tgz', '.tar.bz2')):
        with tarfile.open(path) as t: t.extractall(out)
    else: return out
    marker.write_text('ok'); return out

def kaggle_download(ref, out_root):
    import kagglehub
    p = kagglehub.dataset_download(ref); return Path(p)

def hf_snapshot(repo_id, out_root, repo_type='dataset', allow_patterns=None):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo_id, repo_type=repo_type, local_dir=str(Path(out_root) / repo_id.replace('/', '__')), allow_patterns=allow_patterns))

def hf_imagefolder_export(repo_id, out_dir, max_per_class=None, image_col='image', label_col='label'):
    """يصدّر مجموعة تصنيف من HF إلى <out>/<class>/*.jpg (يعمل مع ClassLabel)."""
    from datasets import load_dataset
    out_dir = Path(out_dir)
    if (out_dir / '.done').exists(): return out_dir
    ds = load_dataset(repo_id); cnt = collections.Counter()
    for split in ds:
        feats = ds[split].features; names = feats[label_col].names if hasattr(feats[label_col], 'names') else None
        for i, ex in enumerate(ds[split]):
            lab = names[ex[label_col]] if names else str(ex[label_col]); lab = re.sub(r'[\\/:*?"<>|]+', '_', lab)
            if max_per_class and cnt[lab] >= max_per_class: continue
            d = out_dir / lab; d.mkdir(parents=True, exist_ok=True)
            ex[image_col].convert('RGB').save(d / f'{split}_{i}.jpg', quality=92); cnt[lab] += 1
    (out_dir / '.done').write_text('ok'); return out_dir

def zenodo_files(record):
    import requests
    j = requests.get(f'https://zenodo.org/api/records/{record}', timeout=60).json()
    out = []
    for f in j.get('files', []):
        link = f.get('links', {}).get('self') or f.get('links', {}).get('download')
        md5 = (f.get('checksum') or '').replace('md5:', '') or None
        out.append({'key': f.get('key') or f.get('filename'), 'url': link, 'md5': md5, 'size': f.get('size')})
    return out

def roboflow_download(workspace, project, version, out_dir, fmt='yolov8'):
    from roboflow import Roboflow
    key = os.environ.get('ROBOFLOW_API_KEY')
    if not key: raise RuntimeError('ROBOFLOW_API_KEY غير موجود في Secrets')
    rf = Roboflow(api_key=key); ds = rf.workspace(workspace).project(project).version(int(version)).download(fmt, location=str(out_dir))
    return Path(ds.location)

# ============================================================ اكتشاف مصادر (وقت التشغيل — لا أسماء مخترعة)
def discover_sources(env_work, kinds=('detection', 'reid', 'make_model', 'plate'), per_query=8):
    """يبحث في Kaggle وHugging Face عن مجموعات مرشحة ويحفظها في candidates.csv لتراجعها وتضيف ما تريد إلى EXTRA_SOURCES."""
    rows = []
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        for k in kinds:
            for q in SEARCH_KEYWORDS.get(k, []):
                try:
                    for d in api.dataset_list(search=q, sort_by='votes')[:per_query]:
                        rows.append({'kind': k, 'platform': 'kaggle', 'ref': d.ref, 'title': d.title, 'size': getattr(d, 'total_bytes', None), 'votes': getattr(d, 'vote_count', None), 'license': getattr(d, 'license_name', None), 'query': q})
                except Exception as e: status('warn', f'kaggle search "{q}": {str(e)[:80]}')
    except Exception as e: status('warn', f'بحث Kaggle غير متاح ({str(e)[:80]}) — تحتاج KAGGLE_USERNAME/KAGGLE_KEY')
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        for k in kinds:
            for q in SEARCH_KEYWORDS.get(k, []):
                try:
                    for d in api.list_datasets(search=q, limit=per_query, sort='downloads', direction=-1):
                        rows.append({'kind': k, 'platform': 'hf', 'ref': d.id, 'title': d.id, 'size': None, 'votes': getattr(d, 'downloads', None), 'license': None, 'query': q})
                except Exception as e: status('warn', f'hf search "{q}": {str(e)[:80]}')
    except Exception as e: status('warn', f'بحث HF غير متاح: {str(e)[:80]}')
    import pandas as pd
    df = pd.DataFrame(rows).drop_duplicates(['platform', 'ref']) if rows else pd.DataFrame(columns=['kind', 'platform', 'ref'])
    p = Path(env_work) / 'candidates.csv'; df.to_csv(p, index=False, encoding='utf-8-sig'); status('ok', f'{len(df)} مرشح → {p}')
    return df

def scan_kaggle_inputs():
    """مجموعات أضفتها في Kaggle (Add Data) تُرى تلقائيًا تحت /kaggle/input."""
    root = Path('/kaggle/input')
    return sorted([p for p in root.iterdir() if p.is_dir()]) if root.exists() else []

# ============================================================ صيغ الكشف → YOLO موحّد
def _write_yolo(lbl_path, rows):
    Path(lbl_path).parent.mkdir(parents=True, exist_ok=True)
    with open(lbl_path, 'w') as f:
        for c, cx, cy, w, h in rows: f.write(f'{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n')

def _xyxy_to_yolo(x1, y1, x2, y2, W, H):
    x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2)); y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
    w, h = x2 - x1, y2 - y1
    if w < 2 or h < 2 or W <= 0 or H <= 0: return None
    return ((x1 + w / 2) / W, (y1 + h / 2) / H, w / W, h / H)

def _img_size(p):
    from PIL import Image
    with Image.open(p) as im: return im.size

def link_or_copy(src, dst):
    dst = Path(dst)
    if dst.exists(): return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try: os.link(src, dst)
    except Exception: shutil.copy2(src, dst)

def read_yolo_yaml(yaml_path):
    import yaml
    d = yaml.safe_load(open(yaml_path, encoding='utf-8')); names = d.get('names')
    if isinstance(names, dict): names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    return d, list(names or [])

def find_yolo_datasets(root):
    out = []
    for dp, dn, fns in os.walk(root):
        for fn in fns:
            if fn.lower() in ('data.yaml', 'dataset.yaml') or (fn.lower().endswith('.yaml') and 'data' in fn.lower()):
                p = Path(dp) / fn
                try:
                    d, names = read_yolo_yaml(p)
                    if names: out.append((p, names))
                except Exception: pass
    return out

def plate_mapper(name):
    n = str(name).lower()
    return 'license_plate' if any(k in n for k in ('plate', 'licen', 'number', 'registration', 'lp')) else None

def convert_yolo_source(yaml_path, names, out_images, out_labels, tag, extra_map=None, max_images=None, seed=0, mapper=None, class_list=None):
    """يقرأ مجموعة YOLO أصلية ويعيد كتابتها بالفئات الموحّدة. يعيد {split: [paths]}."""
    d, _ = read_yolo_yaml(yaml_path); base = Path(yaml_path).parent
    root = Path(d.get('path') or base); root = root if root.is_absolute() else (base / root).resolve()
    class_list = class_list or UNIFIED_DET_CLASSES; mapper = mapper or (lambda n: unify_class(n, extra_map))
    cmap = {i: mapper(n) for i, n in enumerate(names)}
    res = collections.defaultdict(list); rng = random.Random(seed)
    for split_key, split in (('train', 'train'), ('val', 'val'), ('valid', 'val'), ('test', 'test')):
        v = d.get(split_key)
        if not v: continue
        cands = [(root / v), (base / v)]
        imgdir = next((c for c in cands if c.exists()), None)
        if imgdir is None:
            alt = next((base / s / 'images' for s in (split_key, 'valid') if (base / s / 'images').exists()), None)
            imgdir = alt
        if imgdir is None: continue
        files = list_images(imgdir) if imgdir.is_dir() else [Path(l.strip()) for l in open(imgdir) if l.strip()]
        if max_images and len(files) > max_images: rng.shuffle(files); files = files[:max_images]
        for img in files:
            lbl = Path(str(img).replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}')).with_suffix('.txt')
            rows = []
            if lbl.is_file():
                for line in open(lbl):
                    p = line.split()
                    if len(p) >= 5 and int(float(p[0])) in cmap and cmap[int(float(p[0]))] is not None:
                        cls = class_list.index(cmap[int(float(p[0]))])
                        if len(p) > 5:   # مضلّع/segmentation → صندوق
                            xs, ys = [float(v) for v in p[1::2]], [float(v) for v in p[2::2]]
                            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys); rows.append((cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
                        else: rows.append((cls, *[float(v) for v in p[1:5]]))
            if not rows and lbl.is_file() and any(cmap.get(i) is None for i in range(len(names))) and lbl.stat().st_size > 0: continue  # صورة كل أجسامها مُهمَلة (مثل مشاة) → لا نُدخلها كخلفية كاذبة
            name = f'{tag}_{hashlib.md5(str(img).encode()).hexdigest()[:10]}{img.suffix.lower()}'
            link_or_copy(img, out_images / split / name); _write_yolo(out_labels / split / (Path(name).stem + '.txt'), rows); res[split].append(str(out_images / split / name))
    return res

def convert_voc_dir(root, out_images, out_labels, tag, extra_map=None, split='train'):
    res = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if not fn.lower().endswith('.xml'): continue
            try:
                t = ET.parse(Path(dp) / fn).getroot(); size = t.find('size'); W, H = int(float(size.find('width').text)), int(float(size.find('height').text))
                fname = t.findtext('filename'); img = next((c for c in (Path(dp) / fname, Path(dp).parent / 'images' / fname, Path(dp) / 'images' / fname) if c.exists()), None)
                if img is None: continue
                rows = []
                for o in t.findall('object'):
                    u = unify_class(o.findtext('name', ''), extra_map)
                    if u is None: continue
                    bb = o.find('bndbox'); r = _xyxy_to_yolo(*(float(bb.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')), W, H)
                    if r: rows.append((UNIFIED_DET_CLASSES.index(u), *r))
                name = f'{tag}_{hashlib.md5(str(img).encode()).hexdigest()[:10]}{img.suffix.lower()}'
                link_or_copy(img, out_images / split / name); _write_yolo(out_labels / split / (Path(name).stem + '.txt'), rows); res.append(str(out_images / split / name))
            except Exception: continue
    return res

def convert_detrac(root, out_images, out_labels, tag='detrac', every=5, max_images=30000):
    """UA-DETRAC: XML لكل تسلسل (MVI_xxxxx) + صور img00001.jpg. نأخذ كل every-ة إطار. التقسيم بالتسلسل (لا تسرب بين الإطارات)."""
    root = Path(root); xmls = sorted(p for p in root.rglob('*.xml') if p.stem.upper().startswith('MVI'))
    dirs = {p.name.upper(): p for p in root.rglob('MVI_*') if p.is_dir()}
    seqs = [(x, dirs.get(x.stem.upper())) for x in xmls if dirs.get(x.stem.upper())]
    if not seqs: status('warn', 'UA-DETRAC: لم أجد أزواج XML+مجلد صور MVI_*'); return {}
    rng = random.Random(0); order = list(range(len(seqs))); rng.shuffle(order); nv = max(1, len(seqs) // 10)
    res = collections.defaultdict(list); total = 0
    for rank, si in enumerate(order):
        x, d = seqs[si]; split = 'val' if rank < nv else 'train'
        try: seq = ET.parse(x).getroot()
        except Exception: continue
        ign = [tuple(float(b.get(k)) for k in ('left', 'top', 'width', 'height')) for b in seq.findall('.//ignored_region/box')]
        for fr in seq.findall('frame'):
            n = int(fr.get('num'))
            if n % every: continue
            img = d / f'img{n:05d}.jpg'
            if not img.exists(): continue
            W, H = _img_size(img); rows = []
            for tg in fr.findall('.//target'):
                b = tg.find('box'); a = tg.find('attribute')
                u = unify_class((a.get('vehicle_type') if a is not None else 'car') or 'car'); 
                if u is None: u = 'truck' if (a is not None and a.get('vehicle_type') == 'others') else None
                if u is None: continue
                l, t, w, h = (float(b.get(k)) for k in ('left', 'top', 'width', 'height')); r = _xyxy_to_yolo(l, t, l + w, t + h, W, H)
                if r: rows.append((UNIFIED_DET_CLASSES.index(u), *r))
            name = f'{tag}_{x.stem}_{n:05d}.jpg'; link_or_copy(img, out_images / split / name); _write_yolo(out_labels / split / (Path(name).stem + '.txt'), rows); res[split].append(str(out_images / split / name)); total += 1
            if total >= max_images: return dict(res)
    return dict(res)

def coco_vehicle_subset(raw_dir, out_images, out_labels, max_images=20000, tag='coco', workers=32, seed=0):
    """ينزّل التسميات الرسمية (~241MB) ثم صور المركبات فقط من coco_url. لا مشاة: تُهمَل فئة person كليًا."""
    raw_dir = Path(raw_dir); raw_dir.mkdir(parents=True, exist_ok=True)
    zp = download_file('http://images.cocodataset.org/annotations/annotations_trainval2017.zip', raw_dir / 'annotations_trainval2017.zip')
    ex = extract_archive(zp, raw_dir / 'coco_ann'); res = collections.defaultdict(list); rng = random.Random(seed)
    for split_name, split in (('train2017', 'train'), ('val2017', 'val')):
        jf = next(ex.rglob(f'instances_{split_name}.json'), None)
        if jf is None: continue
        j = json.load(open(jf, encoding='utf-8')); cats = {c['id']: unify_class(c['name']) for c in j['categories']}
        imgs = {i['id']: i for i in j['images']}; per = collections.defaultdict(list)
        for a in j['annotations']:
            u = cats.get(a['category_id'])
            if u is None or a.get('iscrowd', 0): continue
            per[a['image_id']].append((u, a['bbox']))
        ids = [i for i in per if i in imgs]; rng.shuffle(ids); ids = ids[: (max_images if split == 'train' else max(500, max_images // 20))]
        def work(iid):
            im = imgs[iid]; name = f'{tag}_{iid:012d}.jpg'; dst = out_images / split / name
            if not dst.exists():
                try: download_file(im['coco_url'].replace('https://', 'http://'), dst, retries=3)
                except Exception: return None
            rows = []
            for u, (x, y, w, h) in per[iid]:
                r = _xyxy_to_yolo(x, y, x + w, y + h, im['width'], im['height'])
                if r and w * h > 100: rows.append((UNIFIED_DET_CLASSES.index(u), *r))
            _write_yolo(out_labels / split / (Path(name).stem + '.txt'), rows); return str(dst)
        with ThreadPoolExecutor(workers) as ex_:
            for r in ex_.map(work, ids):
                if r: res[split].append(r)
        status('ok', f'COCO {split}: {len(res[split])} صورة')
    return dict(res)

def openimages_subset(raw_dir, classes, out_images, out_labels, task_names, max_images=10000, tag='oi', split_map=(('train', 'train'), ('validation', 'val'))):
    """Open Images V7 عبر fiftyone. task_names: أسماء الفئات الموحّدة بنفس ترتيب classes (أو 'license_plate')."""
    import fiftyone as fo, fiftyone.zoo as foz
    res = collections.defaultdict(list)
    for oi_split, split in split_map:
        n = max_images if split == 'train' else max(300, max_images // 15)
        ds = foz.load_zoo_dataset('open-images-v7', split=oi_split, label_types=['detections'], classes=classes, max_samples=n, shuffle=True, seed=0, dataset_name=f'yv_{tag}_{oi_split}', drop_existing_dataset=True)
        for s in ds:
            fp = Path(s.filepath); meta = s.metadata or fo.ImageMetadata.build_for(s.filepath); W, H = meta.width, meta.height; rows = []
            for d in (s.ground_truth.detections if s.ground_truth else []):
                u = unify_class(d.label) if task_names != 'plate' else ('license_plate' if 'plate' in d.label.lower() else None)
                if u is None: continue
                x, y, w, h = d.bounding_box; cls = 0 if task_names == 'plate' else UNIFIED_DET_CLASSES.index(u)
                rows.append((cls, x + w / 2, y + h / 2, w, h))
            if not rows: continue
            name = f'{tag}_{fp.stem}{fp.suffix.lower()}'; link_or_copy(fp, out_images / split / name); _write_yolo(out_labels / split / (Path(name).stem + '.txt'), rows); res[split].append(str(out_images / split / name))
        status('ok', f'Open Images {tag}/{split}: {len(res[split])}')
    return dict(res)

def block_split(paths, frac_val=0.08, block=40, seed=0):
    """للمصادر بلا val: يعزل كتلًا متجاورة (إطارات الفيديو المتتالية تبقى معًا) فلا يتسرب شبه-مكرر إلى val.
    حجم الكتلة يتكيّف مع صغر البيانات، ويبقى التدريب غير فارغ دائمًا."""
    paths = sorted(paths)
    if len(paths) < 2: return paths, []
    block = max(1, min(block, len(paths) // 10)); blocks = [paths[i:i + block] for i in range(0, len(paths), block)]
    rng = random.Random(seed); rng.shuffle(blocks); nv = min(max(1, int(len(blocks) * frac_val)), len(blocks) - 1)
    val = [p for b in blocks[:nv] for p in b]; tr = [p for b in blocks[nv:] for p in b]; return tr, val

def write_detection_yaml(out_root, lists, names, user_weight_paths=None, user_oversample=3, filename='detection.yaml'):
    """lists: {'train':[...], 'val':[...]} ← ملفات txt + yaml. صور بياناتك اليمنية تُكرَّر في قائمة التدريب لزيادة وزنها."""
    out_root = Path(out_root)
    tr = list(lists.get('train', [])) + [p for p in (user_weight_paths or []) for _ in range(max(0, user_oversample - 1))]
    random.Random(0).shuffle(tr)
    (out_root / 'train.txt').write_text('\n'.join(tr)); (out_root / 'val.txt').write_text('\n'.join(lists.get('val', [])))
    import yaml
    y = {'path': str(out_root), 'train': 'train.txt', 'val': 'val.txt', 'names': {i: n for i, n in enumerate(names)}}
    if lists.get('test'):
        (out_root / 'test.txt').write_text('\n'.join(lists['test'])); y['test'] = 'test.txt'
    (out_root / filename).write_text(yaml.safe_dump(y, allow_unicode=True, sort_keys=False)); return out_root / filename

# ============================================================ ReID: بناء manifest موحّد
VERI_RE = re.compile(r'^(\d{4})_c(\d{3})_(\d+)_(\d+)\.(?:jpg|jpeg|png)$', re.I)
GENERIC_RE = re.compile(r'^(\d+)_c(\d+)', re.I)

def scan_reid_dataset(root, name):
    """يتعرّف على: (1) بنية VeRi/CityFlow-ReID (image_train/image_query/image_test بأسماء <pid>_c<cam>_...)، (2) مجلد لكل هوية <pid>/c<cam>_*.jpg."""
    import pandas as pd
    rows = []; root = Path(root)
    dirs = {k: next((p for p in root.rglob(k) if p.is_dir()), None) for k in ('image_train', 'image_query', 'image_test')}
    if dirs['image_train'] is not None:
        for k, sp in (('image_train', 'train'), ('image_query', 'query'), ('image_test', 'gallery')):
            if dirs[k] is None: continue
            for p in list_images(dirs[k]):
                m = VERI_RE.match(p.name) or GENERIC_RE.match(p.name)
                if m: rows.append({'path': str(p), 'pid': f'{name}_{int(m.group(1)):05d}', 'cam': f'{name}_c{int(m.group(2)):03d}', 'dataset': name, 'split': sp})
    else:
        for pid_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
            for p in list_images(pid_dir):
                m = re.search(r'c(\d+)', p.stem, re.I); rows.append({'path': str(p), 'pid': f'{name}_{pid_dir.name}', 'cam': f'{name}_c{m.group(1) if m else "0"}', 'dataset': name, 'split': 'unsplit'})
    return pd.DataFrame(rows, columns=['path', 'pid', 'cam', 'dataset', 'split'])

def finalize_reid_manifest(frames, test_id_frac=0.2, seed=0):
    """يدمج المجموعات. أي مجموعة 'unsplit' تُقسَّم بالهوية: هويات اختبار منفصلة تمامًا، query = صورة لكل (هوية,كاميرا)، والباقي gallery."""
    import pandas as pd
    df = pd.concat([f for f in frames if len(f)], ignore_index=True) if frames else pd.DataFrame(columns=['path', 'pid', 'cam', 'dataset', 'split'])
    out = [df[df.split != 'unsplit']]
    for ds, g in df[df.split == 'unsplit'].groupby('dataset'):
        g = g.copy(); sp = split_identities(g.pid.values, (1 - test_id_frac, 0.0, test_id_frac), seed); g['split'] = np.where(sp == 'test', 'test', 'train')
        te = g[g.split == 'test']; qi = te.groupby(['pid', 'cam']).head(1).index
        multi = te.groupby('pid').cam.nunique(); ok_pid = set(multi[multi >= 2].index)    # يلزم ≥ كاميرتان ليكون للاستعلام صورة صحيحة في كاميرا أخرى
        g.loc[te.index, 'split'] = 'gallery'; g.loc[[i for i in qi if g.loc[i, 'pid'] in ok_pid], 'split'] = 'query'; out.append(g)
    return pd.concat(out, ignore_index=True)

def reid_manifest_check(df):
    """فحص التسرب: لا هوية تدريب في query/gallery لنفس المجموعة."""
    issues = []
    for ds, g in df.groupby('dataset'):
        tr, te = set(g[g.split == 'train'].pid), set(g[g.split.isin(['query', 'gallery'])].pid)
        if tr & te: issues.append(f'{ds}: {len(tr & te)} هوية مشتركة بين التدريب والاختبار (تسرب!)')
    return issues

# ============================================================ فئات المركبة (مجلد لكل فئة)
def scan_class_folders(root, prefix='', coarse='car', min_images=2):
    import pandas as pd
    rows = []
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()) if Path(root).exists() else []:
        ims = list_images(d)
        if len(ims) < min_images: continue
        for p in ims: rows.append({'path': str(p), 'cls': f'{prefix}{d.name}', 'coarse': coarse})
    return pd.DataFrame(rows, columns=['path', 'cls', 'coarse'])

# ============================================================ لوحات: مولّد اصطناعي (للتهيئة فقط — لا يدخل التحقق/الاختبار)
def find_font(prefer_arabic=True):
    cands = []
    try:
        import matplotlib; cands.append(Path(matplotlib.get_data_path()) / 'fonts' / 'ttf' / 'DejaVuSans-Bold.ttf')
    except Exception: pass
    cands += [Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'), Path('/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf')]
    return next((c for c in cands if c.is_file()), None)

def synth_plates(n, out_dir, templates=None, governorates=(), colors=None, seed=0, size=(192, 48), arabic_digit_p=0.0):
    """لوحات اصطناعية بنصوص معروفة لتهيئة قارئ OCR. القوالب قابلة للضبط: {d4},{d5},{d6},{gov}. صِف صيغ لوحاتك الحقيقية في CFG."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    import pandas as pd
    rng = random.Random(seed); out_dir = Path(out_dir); (out_dir / 'images').mkdir(parents=True, exist_ok=True)
    fp = find_font()
    if fp is None: status('warn', 'لا خط متاح للوحات الاصطناعية'); return None
    shape = None
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        shape = lambda s: get_display(arabic_reshaper.reshape(s))
    except Exception: pass
    templates = templates or ['{d5}', '{d6}', '{d4}', '{d5} {gov}', '{d4} {gov}']
    if not shape or not governorates: templates = [t for t in templates if '{gov}' not in t] or ['{d5}']
    colors = colors or [((255, 255, 255), (20, 20, 20)), ((255, 205, 40), (20, 20, 20)), ((30, 90, 170), (245, 245, 245)), ((40, 130, 70), (245, 245, 245)), ((230, 230, 230), (160, 20, 20))]
    AR = '٠١٢٣٤٥٦٧٨٩'; rows = []
    for i in range(n):
        t = rng.choice(templates); digs = lambda k: ''.join(str(rng.randint(0, 9)) for _ in range(k))
        text = t.format(d4=digs(4), d5=digs(5), d6=digs(6), gov=rng.choice(list(governorates)) if governorates else '')
        shown = ''.join(AR[int(c)] if c.isdigit() and rng.random() < arabic_digit_p else c for c in text)
        shown = shape(shown) if (shape and re.search('[\u0600-\u06ff]', shown)) else shown
        bg, fg = rng.choice(colors); W, H = size[0] * 2, size[1] * 2
        im = Image.new('RGB', (W, H), bg); d = ImageDraw.Draw(im); d.rectangle([2, 2, W - 3, H - 3], outline=fg, width=3)
        fs = int(H * rng.uniform(0.5, 0.7)); font = ImageFont.truetype(str(fp), fs)
        bb = d.textbbox((0, 0), shown, font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]
        while tw > W * 0.92 and fs > 12: fs -= 2; font = ImageFont.truetype(str(fp), fs); bb = d.textbbox((0, 0), shown, font=font); tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.text(((W - tw) / 2 - bb[0], (H - th) / 2 - bb[1]), shown, fill=fg, font=font)
        a = np.asarray(im, np.float32); a = a * rng.uniform(0.6, 1.15) + rng.uniform(-20, 20); a += np.random.default_rng(i).normal(0, rng.uniform(0, 12), a.shape)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize(size, Image.BILINEAR)
        if rng.random() < 0.4: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.4)))
        im = im.rotate(rng.uniform(-4, 4), resample=Image.BILINEAR, fillcolor=bg)
        fn = f'synth_{i:06d}.png'; im.save(out_dir / 'images' / fn); rows.append({'file': fn, 'text': text})
    pd.DataFrame(rows).to_csv(out_dir / 'labels.csv', index=False, encoding='utf-8-sig'); return out_dir

# ============================================================ فحص سلامة وجرد
def verify_images(paths, workers=16, sample=None):
    from PIL import Image
    paths = list(paths)
    if sample and len(paths) > sample: paths = random.Random(0).sample(paths, sample)
    def chk(p):
        try:
            with Image.open(p) as im: im.verify()
            return None
        except Exception: return str(p)
    with ThreadPoolExecutor(workers) as ex: bad = [b for b in ex.map(chk, paths) if b]
    return bad

def count_yolo_split(root):
    root = Path(root); out = {}
    for sp in ('train', 'val', 'test'):
        d = root / 'images' / sp
        out[sp] = len(list_images(d)) if d.exists() else 0
    return out

def stage_user_data(src, dst):
    """ينسخ بيانات المستخدم من التخزين الدائم إلى القرص المحلي السريع (rsync إن وُجد)."""
    src, dst = Path(src), Path(dst)
    if not src.exists(): return False
    dst.mkdir(parents=True, exist_ok=True)
    if _have('rsync'): return subprocess.run(['rsync', '-a', '--partial', f'{src}/', f'{dst}/']).returncode == 0
    shutil.copytree(src, dst, dirs_exist_ok=True); return True


def _merge(dst, src):
    for k, v in src.items(): dst[k].extend(v)
    return dst

def adopt_detection(path, tag, out_images, out_labels, extra_map=None, max_images=None, plate=False):
    """يتعرّف على صيغة المجموعة (YOLO / UA-DETRAC / Pascal VOC) ويحوّلها إلى الصيغة الموحّدة. plate=True ← فئة واحدة license_plate."""
    path = Path(path); res = collections.defaultdict(list)
    kw = dict(mapper=plate_mapper, class_list=['license_plate']) if plate else {}
    found = find_yolo_datasets(path)
    if found:
        for k, (y, names) in enumerate(found): _merge(res, convert_yolo_source(y, names, out_images, out_labels, f'{tag}{k}', extra_map, max_images, **kw))
    elif not plate and any(p.is_dir() for p in path.rglob('MVI_*')): _merge(res, convert_detrac(path, out_images, out_labels, tag, max_images=max_images or 30000))
    elif any(path.rglob('*.xml')) and not plate:
        r = convert_voc_dir(path, out_images, out_labels, tag, extra_map, 'train')
        if r:
            tr, va = block_split(r); res['train'] = tr; res['val'] = va
    if res.get('train') and not res.get('val'):
        tr, va = block_split(res['train']); res['train'], res['val'] = tr, va
    return dict(res)

# ============================================================ تقسيم فئات بلا تسرب (مجموعات شبه المكررات)
def dhash_path(p):
    from PIL import Image
    with Image.open(p) as im: g = np.asarray(im.convert('L').resize((9, 8), Image.BILINEAR), np.int16)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())

def near_dup_group_ids(df, thr=6, workers=16):
    """df: path,cls. يعيد مصفوفة معرّفات مجموعات (داخل كل فئة تُجمَّع الصور المتشابهة جدًا) كي لا تنفصل عن بعضها بين train/test."""
    ids = np.zeros(len(df), np.int64); off = 0
    with ThreadPoolExecutor(workers) as ex:
        for c, sub in df.groupby('cls'):
            idx = sub.sort_values('path').index.values; H = []
            for h in ex.map(lambda p: _safe_hash(p), df.loc[idx, 'path'].values): H.append(h)
            g = hamming_groups(np.stack(H), thr); _, inv = np.unique(g, return_inverse=True); ids[df.index.get_indexer(idx)] = inv + off; off += inv.max() + 1
    return ids

def _safe_hash(p):
    try: return dhash_path(p)
    except Exception: return np.zeros(8, np.uint8)

# ============================================================ مصنِّف نوع المركبة من قصاصات بيانات الكشف (متاح دائمًا بلا بيانات يمنية)
def build_crops_from_yolo(img_paths, out_dir, class_names, per_class=2000, min_side=48, pad=0.04, seed=0, max_per_image=4):
    """يقصّ المركبات من صور الكشف المُسمّاة ← مجموعة تصنيف نوع (car/pickup/bus…) بعمود img لمنع تسرب قصاصات الصورة الواحدة بين الأقسام."""
    from PIL import Image
    import pandas as pd
    out_dir = Path(out_dir); rng = random.Random(seed); paths = list(img_paths); rng.shuffle(paths); counts = collections.Counter(); rows = []
    for p in paths:
        if all(counts[c] >= per_class for c in class_names): break
        lbl = Path(str(p).replace(f'{os.sep}images{os.sep}', f'{os.sep}labels{os.sep}')).with_suffix('.txt')
        if not lbl.is_file(): continue
        try: im = Image.open(p).convert('RGB')
        except Exception: continue
        W, H = im.size; made = 0
        for line in open(lbl):
            parts = line.split()
            if len(parts) < 5: continue
            name = class_names[int(float(parts[0]))]
            if counts[name] >= per_class: continue
            cx, cy, w, h = [float(v) for v in parts[1:5]]; bw, bh = w * W, h * H
            if min(bw, bh) < min_side: continue
            box = (max(0, (cx - w / 2) * W - pad * bw), max(0, (cy - h / 2) * H - pad * bh), min(W, (cx + w / 2) * W + pad * bw), min(H, (cy + h / 2) * H + pad * bh))
            d = out_dir / name; d.mkdir(parents=True, exist_ok=True); fp = d / f'{Path(p).stem}_{made}.jpg'
            im.crop(tuple(int(v) for v in box)).save(fp, quality=92); rows.append({'path': str(fp), 'cls': name, 'coarse': name, 'img': str(p)}); counts[name] += 1; made += 1
            if made >= max_per_image: break
    return pd.DataFrame(rows, columns=['path', 'cls', 'coarse', 'img'])
