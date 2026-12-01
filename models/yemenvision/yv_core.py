"""YemenVision — النواة: كشف البيئة (Colab/Kaggle/محلي)، المسارات، الأسرار، الحزم، الحالة القابلة للاستئناف، ميزانية الوقت."""
from __future__ import annotations
import os, sys, json, re, math, time, random, shutil, hashlib, subprocess, importlib, importlib.util, warnings
from pathlib import Path
from datetime import datetime, timezone

warnings.filterwarnings('ignore')
_ICON = {'ok': '✅', 'pause': '⏸️', 'error': '❌', 'warn': '⚠️', 'info': 'ℹ️'}

def status(kind, msg):
    print(_ICON.get(kind, 'ℹ️'), msg, flush=True)

# ------------------------------------------------------------------ JSON / ملفات
def _jd(o):
    try:
        import numpy as np
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
    except Exception:
        pass
    if isinstance(o, Path): return str(o)
    if isinstance(o, (set, tuple)): return list(o)
    return str(o)

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_jd), encoding='utf-8')
    os.replace(tmp, path)

def load_json(path, default=None):
    try: return json.loads(Path(path).read_text(encoding='utf-8'))
    except Exception: return default

def sha256_file(p, chunk=8 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(chunk), b''): h.update(c)
    return h.hexdigest()

def md5_file(p, chunk=8 << 20):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(chunk), b''): h.update(c)
    return h.hexdigest()

def free_gb(path):
    try: return shutil.disk_usage(str(path)).free / 2**30
    except Exception: return float('nan')

def atomic_copy(src, dst):
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp'); shutil.copyfile(src, tmp); os.replace(tmp, dst)

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
def list_images(root):
    out = []
    if not root or not Path(root).exists(): return out
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if os.path.splitext(fn)[1].lower() in IMG_EXT: out.append(Path(dp) / fn)
    return sorted(out)

# ------------------------------------------------------------------ البيئة
def detect_platform():
    if os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or Path('/kaggle/working').exists(): return 'kaggle'
    if importlib.util.find_spec('google.colab') is not None and Path('/content').exists(): return 'colab'
    return 'local'

def get_secret(name):
    """يبحث عن السر: متغيرات البيئة ← Colab Secrets ← Kaggle Secrets."""
    v = os.environ.get(name)
    if v: return v
    try:
        from google.colab import userdata
        v = userdata.get(name)
        if v: return v
    except Exception: pass
    try:
        from kaggle_secrets import UserSecretsClient
        v = UserSecretsClient().get_secret(name)
        if v: return v
    except Exception: pass
    return None

def load_secrets(names=('KAGGLE_USERNAME', 'KAGGLE_KEY', 'HF_TOKEN', 'ROBOFLOW_API_KEY')):
    found = {}
    for n in names:
        v = get_secret(n)
        if v: os.environ[n] = v; found[n] = True
        else: found[n] = False
    kj = Path.home() / '.kaggle' / 'kaggle.json'
    if kj.is_file() and not (found.get('KAGGLE_USERNAME') and found.get('KAGGLE_KEY')):
        d = load_json(kj, {})
        if d.get('username') and d.get('key'):
            os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = d['username'], d['key']
            found['KAGGLE_USERNAME'] = found['KAGGLE_KEY'] = True
    if found.get('HF_TOKEN'): os.environ.setdefault('HUGGING_FACE_HUB_TOKEN', os.environ['HF_TOKEN'])
    return found

class Env:
    """مسارات المشروع. WORK = قرص سريع محلي (للتدريب). STORE = تخزين دائم (Drive / مخرجات Kaggle)."""
    def __init__(self, store_override=None, work_override=None, mount_drive=True):
        self.platform = detect_platform()
        if self.platform == 'colab':
            store = Path('/content/drive/MyDrive/YemenVision_MTMC'); work = Path('/content/yv_work')
            if mount_drive:
                try:
                    from google.colab import drive
                    if not Path('/content/drive/MyDrive').exists(): drive.mount('/content/drive')
                except Exception as e:
                    status('warn', f'تعذّر ربط Drive ({str(e)[:80]}). سيُستخدم /content/yv_store (يضيع عند انتهاء الجلسة!)')
                    store = Path('/content/yv_store')
            if not Path('/content/drive/MyDrive').exists() and store.parts[:3] == ('/', 'content', 'drive'):
                store = Path('/content/yv_store')
        elif self.platform == 'kaggle':
            store = Path('/kaggle/working/YemenVision_MTMC')
            work = Path('/kaggle/temp/yv_work') if Path('/kaggle/temp').exists() else Path('/kaggle/working/_work')
        else:
            store = Path(os.environ.get('YV_STORE', './YemenVision_MTMC')).resolve(); work = Path(os.environ.get('YV_WORK', './yv_work')).resolve()
        if store_override: store = Path(store_override)
        if work_override: work = Path(work_override)
        self.store, self.work = store, work
        self.low_storage = False
        self.data = work / 'data'; self.raw = work / 'raw'; self.cache = work / 'cache'
        self.runs = work / 'runs'; self.models = store / 'models'; self.final = store / 'final_models'
        self.reports = store / 'reports'; self.zoo = (store if self.platform == 'local' else work) / 'model_zoo'; self.user = store / 'user_data'   # أوزان الهياكل الضخمة (GB) خارج Drive/مخرجات Kaggle
        for d in (self.store, self.work, self.data, self.raw, self.cache, self.runs, self.models, self.final, self.reports, self.zoo, self.user):
            d.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault('HF_HOME', str(self.zoo / 'hf')); os.environ.setdefault('TORCH_HOME', str(self.zoo / 'torch'))
        os.environ.setdefault('KAGGLEHUB_CACHE', str(self.raw / 'kagglehub')); os.environ.setdefault('FIFTYONE_DATASET_ZOO_DIR', str(self.raw / 'fiftyone'))
        os.environ.setdefault('YOLO_CONFIG_DIR', str(self.work / 'ultralytics_cfg'))
    def check_storage(self, min_gb=8.0):
        """يضبط وضع التخزين المحدود (Drive المجاني ~15GB وكثيرًا ما يكون ممتلئًا): بلا zip، نسخة نهائية واحدة، مزامنة أخف."""
        f = free_gb(self.store); self.low_storage = (f == f) and f < min_gb
        return {'store_free_gb': round(f, 1), 'low_storage': self.low_storage}
    def summary(self):
        return {'platform': self.platform, 'store': str(self.store), 'work': str(self.work), 'work_free_gb': round(free_gb(self.work), 1), 'store_free_gb': round(free_gb(self.store), 1)}

# ------------------------------------------------------------------ الحزم
def ensure(packages, optional=False, quiet=True):
    """packages: {اسم_الوحدة: اسم_pip}. يثبّت الناقص فقط، ثم يتحقق. يعيد قائمة ما بقي ناقصًا."""
    missing = [pip for mod, pip in packages.items() if importlib.util.find_spec(mod.split('.')[0]) is None]
    if not missing: return []
    status('pause', f'تثبيت: {missing}')
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', *(['-q'] if quiet else []), *missing], capture_output=quiet, text=True)
    importlib.invalidate_caches()
    still = [pip for mod, pip in packages.items() if importlib.util.find_spec(mod.split('.')[0]) is None]
    if still:
        msg = f'تعذّر تثبيت: {still}' + (f' — {r.stderr[-300:]}' if quiet and r.stderr else '')
        if optional: status('warn', msg + ' (اختياري — سيُتخطى)')
        else: raise RuntimeError(msg)
    return still

# ------------------------------------------------------------------ GPU
def gpu_info():
    try:
        import torch
        if not torch.cuda.is_available(): return []
        return [{'index': i, 'name': torch.cuda.get_device_name(i), 'gb': round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)} for i in range(torch.cuda.device_count())]
    except Exception:
        return []

def choose_tier(gpus):
    """S: ≤17GB (T4/P100) | L: ≥22GB (L4/A10/RTX) | XL: ≥38GB (A100-40) | XXL: ≥70GB (A100-80/H100). بلا GPU → CPU."""
    if not gpus: return 'CPU'
    g = max(x['gb'] for x in gpus)
    return 'XXL' if g >= 70 else 'XL' if g >= 38 else 'L' if g >= 22 else 'S' if g >= 10 else 'XS'

# ------------------------------------------------------------------ الحالة القابلة للاستئناف
class State:
    """يسجّل المراحل المنجزة في STORE فتُستأنف الجلسة التالية دون إعادة العمل."""
    def __init__(self, path):
        self.path = Path(path); self.d = load_json(self.path, {}) or {}
    def done(self, key): return bool(self.d.get(key, {}).get('done'))
    def get(self, key, default=None): return self.d.get(key, default)
    def mark(self, key, done=True, **info):
        self.d[key] = {'done': done, 'at': datetime.now(timezone.utc).isoformat(timespec='seconds'), **info}; save_json(self.path, self.d)
    def reset(self, key=None):
        if key is None: self.d = {}
        else: self.d.pop(key, None)
        save_json(self.path, self.d)

class TimeBudget:
    """يوزّع ساعات الجلسة على مراحل التدريب كي ينتهي الخط كاملًا قبل أن تقطع المنصة الجلسة."""
    def __init__(self, total_hours, reserve_frac=0.08):
        self.t0 = time.time(); self.total = float(total_hours); self.reserve = reserve_frac
    def elapsed_h(self): return (time.time() - self.t0) / 3600
    def remaining_h(self): return max(0.0, self.total * (1 - self.reserve) - self.elapsed_h())
    def for_stage(self, name, weights, done=()):
        rem = {k: v for k, v in weights.items() if k not in done}
        if name not in rem: return 0.0
        return max(0.05, self.remaining_h() * rem[name] / sum(rem.values()))
    def expired(self): return self.remaining_h() <= 0.02

def seed_all(seed=20260523):
    random.seed(seed)
    try:
        import numpy as np; np.random.seed(seed)
    except Exception: pass
    try:
        import torch; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception: pass
