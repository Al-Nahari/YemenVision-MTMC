"""يُنشئ دفتر Colab احترافي للتشغيل في المتصفح عبر google-colab-cli.
يدعم: ربط جوجل درايف، تحميل البيانات الضخمة، تدريب جميع النماذج، حفظ كل شيء في درايف.
مصمم للعمل في كل من بيئة Colab والبيئة المحلية بدون أخطاء."""
from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK_PATH = Path("NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = []

# ============================================================================
# Cell 0: Title & Overview
# ============================================================================
cells.append(md("""
# YemenVision-MTMC — التدريب الاحترافي على النماذج العملاقة (Google Colab)

هذا الدفتر مُعد للتشغيل مباشرة في متصفح Google Colab عبر `google-colab-cli` أو محلياً.
يقوم بما يلي تلقائياً:
1. **ربط جوجل درايف** وحفظ جميع النماذج والنتائج هناك
2. **تحميل البيانات الضخمة** (عشرات الجيجابايت) إلى كولاب
3. **تدريب جميع النماذج بشكل مكثف**: كاشف مركبات، ReID عملاق، تصنيف دقيق، OCR لوحات، MTMC
4. **تطبيق بوابات قبول صارمة** قبل اعتماد أي نموذج
5. **توقيع النماذج بـ SHA256** وحفظها في `models/manifest.json`

## التعليمات
1. افتح هذا الدفتر في Google Colab
2. فعّل GPU من: Edit → Notebook settings → Hardware accelerator → GPU (T4/V100)
3. شغّل جميع الخلايا بالترتيب (أو استخدم `Runtime → Run all`)
4. جميع المخرجات تُحفظ تلقائياً في `Google Drive/MyDrive/YemenVision_MTMC/`
"""))

# ============================================================================
# Cell 1: Mount Google Drive & Setup Paths (ROBUST VERSION)
# ============================================================================
cells.append(code(r'''
# ١. ربط جوجل درايف وإعداد المسارات — يعمل في كولاب والمحلي
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, shutil, hashlib, subprocess, importlib.util, warnings
warnings.filterwarnings("ignore")

def status(kind, msg):
    icons = {"ok":"✅","pause":"⏸️","error":"❌","warn":"⚠️","info":"ℹ️","step":"🔹"}
    print(f"{icons.get(kind,'•')} {msg}")

# تحديد المسار الأساسي بدون الاعتماد على __file__ (غير موجود في Jupyter)
_HERE = Path.cwd().resolve()
PROJECT_ROOT = Path('/content/computer_vision') if Path('/content/computer_vision').exists() else _HERE

# إذا فتح الدفتر منفرداً في Colab، نزّل نسخة المشروع من GitHub.
# ضع YV_REPO_URL في Colab Secrets/Environment؛ لا نخمن رابطاً غير معروف.
repo_url = os.environ.get("YV_REPO_URL", "").strip()
if not (PROJECT_ROOT / "tools").exists() and repo_url:
    subprocess.check_call(["git", "clone", "--depth", "1", repo_url, str(PROJECT_ROOT)])
if not (PROJECT_ROOT / "tools").exists():
    status("warn", "لم تُوجد أدوات المشروع. ارفع المستودع أو عيّن YV_REPO_URL قبل تشغيل خلايا التدريب.")

# ربط جوجل درايف (فقط في Colab)
IN_COLAB = False
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=True)
    IN_COLAB = True
    status("ok", "تم ربط جوجل درايف بنجاح")
except Exception as e:
    IN_COLAB = False
    status("info", f"تشغيل خارج كولاب — سيستخدم مجلد محلي: {e}")

# مسارات العمل في درايف (الدائم) أو محلي
if IN_COLAB:
    DRIVE_ROOT = Path('/content/drive/MyDrive/YemenVision_MTMC')
else:
    DRIVE_ROOT = PROJECT_ROOT / "YemenVision_MTMC"

LOCAL_WORK = Path('/content/stage_work') if IN_COLAB else PROJECT_ROOT / "stage_work"
DATA_ROOT  = Path(os.environ.get("YV_DATA_ROOT", str(LOCAL_WORK / "data")))
MODELS_OUT = Path(os.environ.get("YV_MODELS_OUT", str(PROJECT_ROOT / "models")))
RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
RUN_DIR = DRIVE_ROOT / "runs" / RUN_ID
FINAL_MODELS_DIR = DRIVE_ROOT / "final_models"

# إنشاء جميع المجلدات
for p in [DRIVE_ROOT, LOCAL_WORK, DATA_ROOT, RUN_DIR, FINAL_MODELS_DIR, MODELS_OUT]:
    p.mkdir(parents=True, exist_ok=True)

status("step", f"RUN_ID = {RUN_ID}")
status("step", f"PROJECT_ROOT = {PROJECT_ROOT}")
status("step", f"DRIVE_ROOT = {DRIVE_ROOT}")
status("step", f"LOCAL_WORK = {LOCAL_WORK} (سريع — للتدريب المؤقت)")
status("step", f"DATA_ROOT = {DATA_ROOT} (التدريب المحلي في /content)")
status("step", f"FINAL_MODELS_DIR = {FINAL_MODELS_DIR} (النماذج النهائية في درايف)")
status("step", f"MODELS_OUT = {MODELS_OUT} (مجلد المشروع)")

# توثيق GPU
try:
    import torch
    gpu = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu else "CPU"
    status("ok", f"PyTorch {torch.__version__} | GPU: {gpu} | {gpu_name}")
except Exception as e:
    status("warn", f"torch غير متاح: {e}")
'''))

# ============================================================================
# Cell 2: Install Dependencies
# ============================================================================
cells.append(code(r'''
# ٢. تثبيت الاعتمادات — يُثبّت الناقص فقط
import importlib.util, subprocess, sys
REQUIRED = {
    "numpy": "numpy<2.3",
    "pandas": "pandas",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "cv2": "opencv-python-headless",
    "ultralytics": "ultralytics>=8.3.0",
    "timm": "timm",
    "open_clip": "open_clip_torch",
    "motmetrics": "motmetrics",
    "tqdm": "tqdm",
    "requests": "requests",
    "yaml": "pyyaml",
}
missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    status("info", f"تثبيت الاعتمادات الناقصة: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    status("ok", "جميع الاعتمادات موجودة")
'''))

# ============================================================================
# Cell 3: Configuration
# ============================================================================
cells.append(md("## ٣. الإعدادات — عدّل هذه القيم قبل التشغيل إذا لزم الأمر"))
cells.append(code(r'''
from dataclasses import dataclass
import os

@dataclass
class GiantCFG:
    seed: int = 42
    # S هو الإعداد الآمن الافتراضي لبطاقة Colab T4؛ يمكن رفعه صراحة عبر YV_TIER.
    tier: str = os.environ.get("YV_TIER", "S")   # S, L, XL, XXL
    fp16: bool = os.environ.get("YV_FP16", "1") == "1"
    img_size_det: int = int(os.environ.get("YV_IMG_SIZE", "640"))
    det_epochs: int = int(os.environ.get("YV_DET_EPOCHS", "100"))
    det_batch: int = int(os.environ.get("YV_DET_BATCH", "16"))
    reid_epochs: int = int(os.environ.get("YV_REID_EPOCHS", "30"))
    # ViT-L on a T4 cannot safely process 32*6 augmented views at once.
    reid_batch: int = int(os.environ.get("YV_REID_BATCH", "4" if os.environ.get("YV_TIER", "S") == "S" else "16"))
    reid_views: int = int(os.environ.get("YV_REID_VIEWS", "2" if os.environ.get("YV_TIER", "S") == "S" else "4"))
    vehicle_epochs: int = int(os.environ.get("YV_VEH_EPOCHS", "20"))
    plate_epochs: int = int(os.environ.get("YV_PLATE_EPOCHS", "25"))
    max_cache_gb: float = float(os.environ.get("YV_MAX_CACHE_GB", "50"))
    resume: bool = os.environ.get("YV_RESUME", "1") == "1"
    min_reid_map: float = float(os.environ.get("YV_MIN_REID_MAP", "0.60"))
    min_vehicle_top1: float = float(os.environ.get("YV_MIN_VEH_TOP1", "0.70"))
    min_plate_exact: float = float(os.environ.get("YV_MIN_PLATE_EXACT", "0.80"))
    promote_models: bool = os.environ.get("YV_PROMOTE", "1") == "1"
    train_all: bool = os.environ.get("YV_TRAIN_ALL", "1") == "1"

CFG = GiantCFG()
print("⚙️ التكوين الحالي:")
for k, v in CFG.__dict__.items():
    print(f"   {k}: {v}")
'''))

# ============================================================================
# Cell 4: Download internet datasets and giant pretrained weights
# ============================================================================
cells.append(md("## ٤. تنزيل البيانات والنماذج من الإنترنت إلى تخزين Colab المحلي"))
cells.append(code(r'''
# تنزيل قابل للاستئناف: البيانات والأوزان إلى /content فقط؛ Drive للنماذج النهائية والتقارير.
import os, json, subprocess, sys
from pathlib import Path

ASSET_ROOT = LOCAL_WORK / "internet_assets"
ASSET_ROOT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT_ROOT / "tools"))

# لا نعتمد على ملف خارجي؛ هذا fallback يجعل الدفتر يعمل حتى عند رفع ipynb فقط.
try:
    from colab_assets import download_manifest
except ModuleNotFoundError:
    import hashlib, tarfile, zipfile
    from urllib.request import Request, urlopen

    def _sha256(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    def _download(url, destination, expected=None):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        part = destination.with_suffix(destination.suffix + ".part")
        offset = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "YemenVision-Colab/1.0"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with urlopen(Request(url, headers=headers), timeout=180) as response:
            mode = "ab" if offset and getattr(response, "status", 200) == 206 else "wb"
            if mode == "wb": offset = 0
            with part.open(mode) as out:
                while True:
                    block = response.read(8 * 1024 * 1024)
                    if not block: break
                    out.write(block)
        part.replace(destination)
        if expected and _sha256(destination).lower() != expected.lower():
            destination.unlink(missing_ok=True)
            raise ValueError(f"SHA256 mismatch: {destination}")
        return destination

    def _extract(archive, destination):
        destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
        if str(archive).lower().endswith(".zip"):
            with zipfile.ZipFile(archive) as z: z.extractall(destination)
        else:
            with tarfile.open(archive) as t: t.extractall(destination)

    def download_manifest(manifest_path, root):
        spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        results = {}
        for item in spec.get("assets", []):
            target = Path(root) / item.get("file", item["name"])
            if target.exists() and item.get("sha256") and _sha256(target) == item["sha256"]:
                results[item["name"]] = {"status": "cached", "path": str(target)}
                continue
            path = _download(item["url"], target, item.get("sha256"))
            if item.get("extract_to"):
                _extract(path, Path(root) / item["extract_to"])
            if item.get("data_target"):
                source = Path(root) / item["extract_to"] if item.get("extract_to") else path
                destination = Path(root).parent / item["data_target"]
                if source.is_dir(): shutil.copytree(source, destination, dirs_exist_ok=True)
                else: shutil.copy2(source, destination)
            results[item["name"]] = {"status": "downloaded", "path": str(path)}
        return results

# 1) روابط HTTP ثابتة يضعها المستخدم في configs/colab_assets.json.
asset_manifest = PROJECT_ROOT / "configs" / "colab_assets.json"
if asset_manifest.exists():
    results = download_manifest(asset_manifest, ASSET_ROOT)
    print(json.dumps(results, ensure_ascii=False, indent=2))
else:
    status("info", "لا يوجد configs/colab_assets.json؛ سيُستخدم Kaggle/HuggingFace أدناه عند تفعيلهما")

# 2) Kaggle: كل شيء داخل الدفتر؛ تُقرأ المفاتيح من Colab Secrets.
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
try:
    from google.colab import userdata
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        value = userdata.get(key)
        if value:
            os.environ[key] = value
except Exception:
    pass

# إذا لم توجد أسرار Kaggle، اطلبها من المستخدم داخل الدفتر.
# لا يتم عرض API Token أثناء الكتابة ولا يُحفظ في Drive أو في ملفات المشروع.
if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY"):
    from getpass import getpass
    print("أدخل بيانات Kaggle لتفعيل التنزيل من Kaggle API")
    kaggle_username = input("Kaggle username: ").strip()
    kaggle_token = getpass("Kaggle API token (hidden): ").strip()
    if not kaggle_username or not kaggle_token:
        raise RuntimeError("Kaggle username و API token مطلوبان لتنزيل البيانات")
    os.environ["KAGGLE_USERNAME"] = kaggle_username
    os.environ["KAGGLE_KEY"] = kaggle_token
    status("ok", "تم استلام بيانات Kaggle في الذاكرة فقط")

# VeRi هو المصدر الموجود في الدفاتر السابقة. أضف مصادر الكشف/OCR/MTMC المرخصة هنا
# أو عرّف KAGGLE_DATASETS في Secrets بصيغة owner/dataset,owner/dataset.
default_kaggle = ["abhyudaya12/veri-vehicle-re-identification-dataset"]
kaggle_slugs = [x.strip() for x in os.environ.get("KAGGLE_DATASETS", ",".join(default_kaggle)).split(",") if x.strip()]
mapping_text = os.environ.get(
    "KAGGLE_DATA_TARGETS",
    "abhyudaya12/veri-vehicle-re-identification-dataset=data/ReID_uploads/VeRi",
)
mappings = dict(item.split("=", 1) for item in mapping_text.split(",") if "=" in item)
import kagglehub
for slug in kaggle_slugs:
    target = ASSET_ROOT / "kaggle" / slug.replace("/", "__")
    target.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = kagglehub.dataset_download(slug, output_dir=str(target))
        status("ok", f"Kaggle downloaded: {slug} -> {downloaded}")
        if slug in mappings:
            destination = LOCAL_WORK / mappings[slug]
            # kagglehub قد يعيد مسار الكاش `/kaggle/input/...` بدلاً من output_dir.
            # انسخ المصدر الفعلي الذي أعادته المكتبة، وليس المجلد المتوقع فقط.
            source = Path(downloaded)
            if not source.exists() or not any(source.rglob("*")):
                source = target
            if not source.exists() or not any(source.rglob("*")):
                raise RuntimeError(f"Kaggle dataset path is empty: {source}")
            shutil.copytree(source, destination, dirs_exist_ok=True)
            status("ok", f"Kaggle data mapped to training root: {destination}")
    except Exception as exc:
        status("error", f"Kaggle download failed for {slug}: {exc}")
        raise

# 3) Hugging Face: ضع HF_DATASETS في متغير البيئة بصيغة repo_id أو repo_id:path.
hf_repos = [x.strip() for x in os.environ.get("HF_DATASETS", "").split(",") if x.strip()]
if hf_repos:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    from huggingface_hub import snapshot_download
    for repo in hf_repos:
        local = ASSET_ROOT / "huggingface" / repo.replace("/", "__")
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(local), resume_download=True)
        status("ok", f"HuggingFace downloaded: {repo} -> {local}")

# 4) اجعل كاش النماذج العملاقة محلياً؛ لن تُكتب أوزانها إلى Drive.
os.environ["TORCH_HOME"] = str(LOCAL_WORK / "torch_cache")
os.environ["HF_HOME"] = str(LOCAL_WORK / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(LOCAL_WORK / "hf_cache")
os.environ["XDG_CACHE_HOME"] = str(LOCAL_WORK / "cache")
status("ok", f"Model caches: {LOCAL_WORK}")
status("info", "أوزان DINOv2/OpenCLIP/EVA02 ستُنزل تلقائياً عند إنشاء المُرمِّز إلى كاش /content")
'''))

# Cell 5: Data Inventory & Upload
# ============================================================================
cells.append(md("## ٥. جرد البيانات وفحص السلامة"))
cells.append(code(r'''
# جرد البيانات وفحص سلامتها — يدعم عشرات الجيجابايت دون تحميل كل شيء في الذاكرة
from pathlib import Path
import hashlib, json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def sha256_file(path: Path, chunk=1024*1024):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

def list_images(root: Path):
    if not root.exists():
        return []
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]

def inspect_folder(label: str, root: Path):
    paths = list_images(root)
    bad, seen, dup, total_bytes = [], {}, [], 0
    def work(p):
        try:
            with Image.open(p) as im:
                im.verify()
            return str(p), sha256_file(p), p.stat().st_size, None
        except Exception as e:
            return str(p), None, 0, str(e)
    if paths:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(work, p) for p in paths]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"فحص {label}"):
                p, digest, size, err = fut.result()
                total_bytes += size
                if err:
                    bad.append((p, err))
                elif digest in seen:
                    dup.append((p, seen[digest]))
                else:
                    seen[digest] = p
    return {"label": label, "n": len(paths), "bad": bad, "dup": dup,
            "total_gb": round(total_bytes / (1024**3), 3), "sha_count": len(seen)}

INVENTORY = {}
data_sources = [
    ("veri", DATA_ROOT / "ReID_uploads" / "VeRi"),
    ("yemen_reid", DATA_ROOT / "yemen_reid_ids"),
    ("vehicle_crops", DATA_ROOT / "vehicle_class_crops"),
    ("plates", DATA_ROOT / "plates"),
    ("mtmc_videos", DATA_ROOT / "mtmc_videos"),
]

for name, root in data_sources:
    if root.exists():
        INVENTORY[name] = inspect_folder(name, root)
        r = INVENTORY[name]
        status("ok", f"{name}: {r['n']} صورة، {r['total_gb']} GB، تالف={len(r['bad'])} مكرر={len(r['dup'])}")
    else:
        status("warn", f"{name}: غير موجود في {root}")
        INVENTORY[name] = {"n": 0, "total_gb": 0, "bad": [], "dup": []}

# حفظ الجرد في درايف/المشروع
(RUN_DIR / "inventory.json").write_text(json.dumps(INVENTORY, indent=2, ensure_ascii=False), encoding="utf-8")
status("ok", f"تم حفظ جرد البيانات في {RUN_DIR / 'inventory.json'}")

total_gb = sum(r.get('total_gb', 0) for r in INVENTORY.values())
status("info", f"إجمالي حجم البيانات: {total_gb:.2f} GB")

if total_gb == 0:
    raise RuntimeError(
        "لا توجد بيانات بعد التنزيل. عيّن KAGGLE_DATASETS/HF_DATASETS أو أنشئ "
        "configs/colab_assets.json بروابط مرخصة، ثم أعد تشغيل خلية التنزيل. "
        "لن يبدأ التدريب ببيانات فارغة."
    )
'''))

# ============================================================================
# Cell 5: Train Detector
# ============================================================================
cells.append(md("## ٥. تدريب كاشف المركبات (YOLO11) مع استئناف نقاط تفتيش"))
cells.append(code(r'''
import sys
# إضافة tools إلى المسار دون استخدام __file__
_TOOLS_DIR = PROJECT_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from train_detector import train_detector, PRODUCTION_9_CLASSES, YEMEN_21_CLASSES

classes = PRODUCTION_9_CLASSES
det_data = DATA_ROOT / "vehicle_crops"
det_output = LOCAL_WORK / "detector"

det_manifest = None
if det_data.exists() and any(det_data.iterdir()):
    det_manifest = train_detector(
        data_dir=det_data,
        output_dir=det_output,
        model_variant="yolo11m",
        epochs=CFG.det_epochs,
        batch=CFG.det_batch,
        imgsz=CFG.img_size_det,
        resume=CFG.resume,
        seed=CFG.seed,
        device="0",
        classes=classes,
    )
    # نسخ أفضل أوزان إلى درايف (الدائم)
    best_weights = det_output / "best.pt"
    if best_weights.exists():
        drive_dest = FINAL_MODELS_DIR / "detector.pt"
        shutil.copy2(best_weights, drive_dest)
        status("ok", f"تم نسخ الكاشف إلى درايف: {drive_dest}")
    status("ok", f"تدريب الكاشف مكتمل: mAP50={det_manifest.get('val_metrics', {}).get('map50', 0):.4f}")
else:
    status("warn", "لا توجد بيانات للكاشف في vehicle_crops/ — يُتخطى")
'''))

# ============================================================================
# Cell 6: Giant Encoder
# ============================================================================
cells.append(md("## ⑥. المُرمِّز العملاق (Giant Encoder) — DINOv2-giant + OpenCLIP bigG (+ EVA02)"))
cells.append(code(r'''
from train_giant_reid import GiantReIDEncoder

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
backbones = BACKBONES_BY_TIER[CFG.tier]

encoder = GiantReIDEncoder(
    backbones=backbones,
    embed_dim=768,
    n_ids=100,
    fp16=CFG.fp16,
    device="cuda",
)
total_dim = sum(b['dim'] for b in backbones)
status("ok", f"المُرمِّز العملاق جاهز: {CFG.tier}، الأبعاد={total_dim}، الجهاز=cuda، FP16={CFG.fp16}")
'''))

# ============================================================================
# Cell 7: Train Giant ReID
# ============================================================================
cells.append(md("## ⑦. تدريب ReID العملاق (ID + Triplet + Circle) مع مقاييس mAP/CMC"))
cells.append(code(r'''
from train_giant_reid import train_giant_reid

reid_data = DATA_ROOT / "yemen_reid_ids"
if not reid_data.exists():
    veri_candidate = DATA_ROOT / "ReID_uploads" / "VeRi"
    if veri_candidate.exists():
        reid_data = veri_candidate
        status("info", f"سيُستخدم VeRi تلقائياً لتدريب ReID: {reid_data}")
reid_output = LOCAL_WORK / "reid"

reid_manifest = None
if reid_data.exists() and any(reid_data.iterdir()):
    reid_manifest = train_giant_reid(
        data_dir=reid_data,
        output_dir=reid_output,
        backbones=backbones,
        embed_dim=768,
        epochs=CFG.reid_epochs,
        batch=CFG.reid_batch,
        views_per_image=CFG.reid_views,
        lr=1e-4,
        seed=CFG.seed,
        device="cuda",
        fp16=CFG.fp16,
        resume=CFG.resume,
    )
    # نسخ إلى درايف
    best_weights = reid_output / "best.pt"
    if best_weights.exists():
        drive_dest = FINAL_MODELS_DIR / "giant_reid.pt"
        shutil.copy2(best_weights, drive_dest)
        status("ok", f"تم نسخ ReID العملاق إلى درايف: {drive_dest}")
    status("ok", f"تدريب ReID مكتمل: mAP={reid_manifest.get('eval_metrics', {}).get('mAP', 0):.4f}")
else:
    status("warn", "لا توجد بيانات ReID في yemen_reid_ids/ — يُتخطى")
'''))

# ============================================================================
# Cell 8: Train Vehicle Classifier
# ============================================================================
cells.append(md("## ⑧. تصنيف المركبات الدقيق (تاكسي / هايلكس / دايو …) مع رفض غير معروف"))
cells.append(code(r'''
from train_vehicle_classifier import train_vehicle_classifier

veh_data = DATA_ROOT / "vehicle_class_crops"
veh_output = LOCAL_WORK / "vehicle_classifier"

veh_manifest = None
if veh_data.exists() and any(veh_data.iterdir()):
    veh_manifest = train_vehicle_classifier(
        data_dir=veh_data,
        output_dir=veh_output,
        backbones=backbones,
        epochs=CFG.vehicle_epochs,
        seed=CFG.seed,
        device="cuda",
        fp16=CFG.fp16,
        min_per_class=20,
        unknown_threshold=0.60,
        promote=CFG.promote_models,
        models_dir=MODELS_OUT,
    )
    status("ok", f"تصنيف المركبات مكتمل: الدقة={veh_manifest.get('accuracy', 0):.4f}")
else:
    status("warn", "لا توجد بيانات تصنيف المركبات — يُتخطى")
'''))

# ============================================================================
# Cell 9: Train Plate OCR
# ============================================================================
cells.append(md("## ⑨. كاشف اللوحات + قارئ OCR (CRNN-CTC)"))
cells.append(code(r'''
from train_plate_ocr import train_plate_ocr

plate_data = DATA_ROOT / "plates"
plate_output = LOCAL_WORK / "plate_ocr"
labels_csv = plate_data / "labels.csv"

ocr_manifest = None
if plate_data.exists() and labels_csv.is_file():
    ocr_manifest = train_plate_ocr(
        labels_csv=labels_csv,
        images_dir=plate_data / "images",
        output_dir=plate_output,
        epochs=CFG.plate_epochs,
        batch=32,
        lr=1e-3,
        seed=CFG.seed,
        device="cuda",
        img_h=32,
        img_w=128,
        promote=CFG.promote_models,
        models_dir=MODELS_OUT,
    )
    status("ok", f"OCR اللوحات مكتمل: CER={ocr_manifest.get('cer', 0):.4f}, مطابقة تامة={ocr_manifest.get('exact_match', 0):.4f}")
else:
    status("warn", "لا توجد بيانات لوحات — يُتخطى")
'''))

# ============================================================================
# Cell 10: MTMC
# ============================================================================
cells.append(md("## ⑩. MTMC — تتبع متعدد الكاميرات وربط عالمي بين الكاميرات"))
cells.append(code(r'''
from train_mtmc import run_mtmc

video_data = DATA_ROOT / "mtmc_videos"
mtmc_output = LOCAL_WORK / "mtmc"

mtmc_manifest = None
if video_data.exists() and any(video_data.glob("*.mp4")):
    mtmc_manifest = run_mtmc(
        video_dir=video_data,
        output_dir=mtmc_output,
        detector_path=MODELS_OUT / "detector.pt" if (MODELS_OUT / "detector.pt").exists() else None,
        encoder=encoder,
        cfg={
            "tracker": "bytetrack.yaml",
            "det_conf": 0.25,
            "appearance_weight": 0.5,
            "plate_weight": 0.3,
            "class_weight": 0.15,
            "plate_exact_bonus": 0.35,
            "assoc_threshold": 0.45,
            "max_gap_s": 600.0,
            "min_tracklet_len": 8,
            "max_crops_per_tracklet": 24,
            "device": "cuda",
            "cam_clock_offsets": {},
        },
        max_frames_per_video=None,
    )
    status("ok", f"MTMC مكتمل: {mtmc_manifest.get('n_tracklets', 0)} مسار → {mtmc_manifest.get('n_global_ids', 0)} معرف عالمي")
else:
    status("warn", "لا توجد فيديوهات MTMC — يُتخطى")
'''))

# ============================================================================
# Cell 11: Evaluation & Promotion
# ============================================================================
cells.append(md("## ⑪. بوابات القبول والترقية — ما لم يُقَس لا يُعتمد"))
cells.append(code(r'''
from evaluate_and_promote import main as eval_main
import sys

eval_args = ["--models-dir", str(MODELS_OUT)]
if CFG.promote_models:
    eval_args += ["--promote-passed"]

# جمع مسارات التشغيل للتقييم
runs_to_eval = []
if det_manifest: runs_to_eval.append(("--detector-run", str(Path(det_manifest.get("best_weights", "")).parent)))
if reid_manifest: runs_to_eval.append(("--reid-run", str(Path(reid_manifest.get("best_weights", "")).parent)))
if veh_manifest: runs_to_eval.append(("--vehicle-run", str(Path(veh_manifest.get("best_weights", "")).parent)))
if ocr_manifest: runs_to_eval.append(("--ocr-run", str(Path(ocr_manifest.get("best_weights", "")).parent)))

for flag, path in runs_to_eval:
    eval_args += [flag, path]

if runs_to_eval:
    sys.argv = ["evaluate_and_promote.py"] + eval_args
    eval_main()
else:
    status("warn", "لا توجد نتائج للتقييم")
'''))

# ============================================================================
# Cell 12: Final Smoke Test & Save Manifests to Drive
# ============================================================================
cells.append(md("## ⑫. اختبار نهائي وحفظ كل شيء في جوجل درايف"))
cells.append(code(r'''
import sys
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from yemenvision.registry import ModelRegistry
import hashlib, json

def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

# اختبار تحميل النماذج من المجلد
try:
    reg = ModelRegistry(str(MODELS_OUT), trusted_models_only=True)
    det = reg.select("detector")
    status("ok", f"الكاشف المرقّى صالح: {det.path.name} (sha256={det.sha256[:16]}...)")
except Exception as e:
    status("error", f"فشل تحميل الكاشف: {e}")

try:
    reg.select("giant_reid")
    status("ok", "مُرمِّز ReID العملاق صالح للتطبيق")
except Exception as e:
    status("warn", f"ReID غير جاهز للإنتاج: {e}")

# حفظ manifest محدث في درايف
manifest_path = MODELS_OUT / "manifest.json"
if manifest_path.exists():
    drive_manifest = FINAL_MODELS_DIR / "manifest.json"
    shutil.copy2(manifest_path, drive_manifest)
    status("ok", f"تم حفظ manifest في درايف: {drive_manifest}")

# لا تعتمد على بقاء /content: انسخ كل النماذج الناتجة إلى Drive فقط في النهاية.
for source_dir in [MODELS_OUT, LOCAL_WORK / "detector", LOCAL_WORK / "reid",
                   LOCAL_WORK / "vehicle_classifier", LOCAL_WORK / "plate_ocr"]:
    if source_dir.exists():
        for artifact in source_dir.glob("*.pt"):
            shutil.copy2(artifact, FINAL_MODELS_DIR / artifact.name)
            status("ok", f"حُفظ النموذج النهائي في Drive: {FINAL_MODELS_DIR / artifact.name}")

# حفظ تقرير التشغيل النهائي
final_report = {
    "run_id": RUN_ID,
    "created_at": datetime.now(timezone.utc).isoformat() + "Z",
    "tier": CFG.tier,
    "fp16": CFG.fp16,
    "inventory": INVENTORY,
    "detector": det_manifest,
    "reid": reid_manifest,
    "vehicle_classifier": veh_manifest,
    "plate_ocr": ocr_manifest,
    "mtmc": mtmc_manifest,
    "models_dir": str(MODELS_OUT),
    "final_models_dir": str(FINAL_MODELS_DIR),
}
(RUN_DIR / "final_report.json").write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
shutil.copy2(RUN_DIR / "final_report.json", FINAL_MODELS_DIR / f"report_{RUN_ID}.json")
status("ok", f"تم حفظ التقرير النهائي في درايف: {FINAL_MODELS_DIR / f'report_{RUN_ID}.json'}")

print("\n" + "="*70)
print("🎉 اكتمل التدريب الاحترافي بنجاح!")
print(f"📁 جميع النماذج والنتائج في: {DRIVE_ROOT}")
print(f"📁 النماذج النهائية: {FINAL_MODELS_DIR}")
print("="*70)
'''))

# ============================================================================
# Embed the required project code so uploading only this notebook is enough.
# ============================================================================
_embedded_files = {}
for _relative in [
    "tools/train_detector.py", "tools/train_giant_reid.py",
    "tools/train_vehicle_classifier.py", "tools/train_plate_ocr.py",
    "tools/train_mtmc.py", "tools/evaluate_and_promote.py",
    "tools/promote_model.py", "tools/colab_assets.py",
    "src/yemenvision/__init__.py", "src/yemenvision/registry/__init__.py",
    "src/yemenvision/registry/registry.py",
]:
    _source = Path(_relative)
    if _source.exists():
        _embedded_files[_relative] = _source.read_text(encoding="utf-8")

_bootstrap = r'''
# Bootstrap: ينشئ نسخة الأدوات داخل /content حتى يعمل الدفتر منفرداً.
from pathlib import Path
import sys
_embedded = __EMBEDDED_FILES__
for _name, _text in _embedded.items():
    _path = PROJECT_ROOT / _name
    _path.parent.mkdir(parents=True, exist_ok=True)
    _path.write_text(_text, encoding="utf-8")
if str(PROJECT_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
status("ok", f"تم تجهيز أدوات التدريب داخل {PROJECT_ROOT}")
'''.replace("__EMBEDDED_FILES__", repr(_embedded_files))
cells.insert(2, code(_bootstrap))

# ============================================================================
# Build notebook
# ============================================================================
nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "colab": {
            "gpu_type": "t4",
            "provenance": [],
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Notebook created:", NOTEBOOK_PATH)
