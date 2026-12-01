# دليل التدريب الاحترافي — YemenVision MTMC

هذا النظام يُمكّنك من تطوير نماذج عملاقة على بيانات بعشرات الجيجابايت باستخدام **Google Colab CLI** أو محلياً، مع بوابات قبول صارمة قبل اعتماد أي نموذج.

---

##構 trúc المجلدات (البيانات)

```text
data/
├── ReID_uploads/
│   └── VeRi/
│       ├── image_train/     # VeRi train (optional)
│       ├── image_query/     # VeRi query (optional)
│       └── image_test/      # VeRi gallery (optional)
├── yemen_reid_ids/          # معرّفات مركبات يمنية: <id>/c<cam>_*.jpg
├── vehicle_class_crops/     # تصنيف دقيق: <class>/*.jpg  (تاكسي، هايلكس، دايو …)
├── plates/
│   ├── images/              # صور لوحات
│   └── labels.csv           # أعمدة: file,text
└── mtmc_videos/             # <cam_id>.mp4 (فيديوهات متعددة الكاميرات)
```

---

## التشغيل عبر Google Colab CLI (مُوصى به للبيانات الضخمة)

### 1. تثبيت الأداة والمصادقة

```bash
pip install google-colab-cli
colab auth
# افتح الرابط الذي يظهر، نسخ رمز المصادقة وألصقه في المحطة
```

### 2. تشغيل دفتر التطوير

```bash
colab exec NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb
```

الدفتر يعمل بشكل غير تفاعلي (non-interactive) ويمكن مراقبته عبر سجلات Colab.

### 3. متغيرات البيئة القابلة للتعديل

| المتغير | القيمة الافتراضية | الوصف |
|---------|----------------|------|
| `YV_TIER` | `XL` | طبقة النموذج: S, L, XL, XXL |
| `YV_FP16` | `1` | تفعيل الدقة المختلطة (FP16) |
| `YV_DET_EPOCHS` | `100` | عدد دورات تدريب الكاشف |
| `YV_REID_EPOCHS` | `30` | عدد دورات تدريب ReID |
| `YV_RESUME` | `1` | استئناف من نقاط تفتيش إذا توفر |
| `YV_PROMOTE` | `1` | ترقية النماذج الناجحة تلقائياً إلى `models/` |
| `YV_MIN_REID_MAP` | `0.60` | الحد الأدنى لقبول mAP لـ ReID |
| `YV_MIN_VEH_TOP1` | `0.70` | الحد الأدنى لقبول دقة تصنيف المركبات |
| `YV_MIN_PLATE_EXACT` | `0.80` | الحد الأدنى لقبول مطابقة اللوحات التامة |

---

## التشغيل محلياً عبر CLI موحد (`yv train`)

### مساعدة الأوامر

```bash
python tools/yemen_train.py --help
```

### أمثلة عملية

#### أ) تدريب كاشف المركبات (YOLO11m)

```bash
python tools/yemen_train.py detector \
  --data ./data/vehicle_crops \
  --output runs/detector \
  --variant yolo11m \
  --epochs 100 \
  --batch 16 \
  --imgsz 640 \
  --resume \
  --promote \
  --models-dir models
```

#### ب) تدريب المُرمِّز العملاق (Giant ReID)

```bash
python tools/yemen_train.py giant-reid \
  --data ./data/yemen_reid_ids \
  --output runs/giant_reid \
  --tier XL \
  --epochs 30 \
  --batch 32 \
  --views 6 \
  --promote \
  --models-dir models
```

#### ج) تصنيف المركبات الدقيق

```bash
python tools/yemen_train.py vehicle-cls \
  --data ./data/vehicle_class_crops \
  --output runs/vehicle \
  --tier XL \
  --epochs 20 \
  --min-per-class 20 \
  --unknown-threshold 0.60 \
  --promote \
  --models-dir models
```

#### د) تدريب OCR اللوحات

```bash
python tools/yemen_train.py plate-ocr \
  --labels-csv ./data/plates/labels.csv \
  --images-dir ./data/plates/images \
  --output runs/plate \
  --epochs 25 \
  --batch 32 \
  --promote \
  --models-dir models
```

#### ه) تشغيل MTMC (تتبع متعدد الكاميرات)

```bash
python tools/yemen_train.py mtmc \
  --videos ./data/mtmc_videos \
  --output runs/mtmc \
  --detector models/detector.pt \
  --tier XL \
  --device cuda
```

#### و) التقييم والترقية ضد بوابات القبول

```bash
python tools/yemen_train.py evaluate \
  --detector-run runs/detector \
  --reid-run runs/giant_reid \
  --vehicle-run runs/vehicle \
  --ocr-run runs/plate \
  --baseline-reid-map 0.55 \
  --models-dir models \
  --promote
```

#### ز) التحقق من صحة جميع النماذج

```bash
python tools/yemen_train.py validate --models-dir models --json
```

---

## بوابات القبول (Quality Gates)

يجب أن يجتاز كل نموذج جميع البوابات قبل اعتماده:

| النموذج | المقياس | الحد الأدنى | الاتجاه |
|---------|---------|-----------|---------|
| كاشف المركبات | mAP50 | ≥ 0.50 | أعلى أفضل |
| كاشف المركبات | mAP50-95 | ≥ 0.30 | أعلى أفضل |
| كاشف المركبات | Precision | ≥ 0.50 | أعلى أفضل |
| كاشف المركبات | Recall | ≥ 0.40 | أعلى أفضل |
| ReID عملاق | mAP | ≥ 0.60 | أعلى أفضل |
| ReID عملاق | Rank-1 | ≥ 0.50 | أعلى أفضل |
| ReID عملاق | mAP 95% CI lower | ≥ 0.50 | أعلى أفضل |
| ReID عملاق | Must beat baseline | نعم | إلزامي |
| تصنيف المركبات | Top-1 | ≥ 0.70 | أعلى أفضل |
| تصنيف المركبات | Top-1 (with reject) | ≥ 0.75 | أعلى أفضل |
| OCR اللوحات | CER | ≤ 0.20 | أقل أفضل |
| OCR اللوحات | Exact match | ≥ 0.80 | أعلى أفضل |

---

## هيكل المخرجات

```
runs/
├── detector/
│   ├── <RUN_ID>/
│   │   ├── data.yaml
│   │   ├── weights/best.pt
│   │   └── run_manifest.json
│   ├── best.pt              # أفضل أوزان (للاستخدام المباشر)
│   └── run_manifest.json
├── giant_reid/
├── vehicle_classifier/
├── plate_ocr/
└── mtmc/

models/
├── detector.pt              # الكاشف المعتمد (موقع بـ SHA256)
├── giant_reid.pt            # المُرمِّز العملاق المعتمد
├── vehicle_classifier.pt    # classificateur المعتمد
├── plate_ocr.pt             # قارئ اللوحات المعتمد
├── manifest.json            # سجل جميع النماذج مع بصمات SHA256
└── production_manifest.json # سجل الإنتاج مع حالة البوابات
```

---

## تقسيم البيانات بدون تسرب (No Leakage)

- **ReID:** التقسيم يُجرى على مستوى **الهويات (IDs)** وليس الصور، لمنع دخول إطارات نفس المركبة إلى train و test معًا.
- **تصنيف المركبات:** يتم تجميع الصور المتشابهة جداً (near-duplicates) عبر **dHash**، ثم يُجرى التقسيم على مستوى المجموعات، بحيث لا تظهر صورة قريبة من صورة الاختبار في التدريب.
- **OCR اللوحات:** التقسيم يُجرى على مستوى **نصوص اللوحات الفريدة**، لمنع ظهور نفس اللوحة في train و test.

---

## توقيع النماذج وأمان السلاسل الإمدادية

كل نموذج يتم ترقيته إلى `models/` يحصل على:
1. **بصمة SHA-256** تُسجل في `manifest.json`
2. **تحقق من سلامة ZIP** قبل التحميل (كشف الملفات الناقصة/المقصوصة)
3. **تحقق من بنية checkpoint** (فئات الكاشف، أوصاف ReID، إلخ)
4. **منع fallback صامت** إلى نموذج غير موثق (`trusted_models_only=true`)

---

## متطلبات الأجهزة

| المكون | الحد الأدنى | المُوصى به |
|---------|-----------|-----------|
| GPU | T4 / 16GB VRAM | A100 / 80GB VRAM |
| RAM | 32GB | 128GB+ |
| قرص | 500GB SSD | 2TB NVMe |
| البيانات | 10GB | عشرات GB |

---

## تحذيرات مهمة

1. **البيانات هي الحكم:** النظام يُعلن `NOT_EVALUATED` لأي مكون لا توجد له بيانات كافية، ولا يخترع مقاييس.
2. **المراجع (Licenses):** Ultralytics/YOLO برخصة AGPL-3.0؛ أوزان OpenCLIP/DINOv2/EVA02 لكل منها رخصتها — راجعها قبل الاستخدام التجاري.
3. **خصوصية اللوحات:** اللوحات تُماسح وتُ хеش، وكل عملية تُسجل في سجل التدقيق (audit_log.jsonl).
4. **ReID الحالي:** النماذج الموجودة (`reid_best.pt` تالف، `reid_0.pt` هندسته غير مدعومة) تحتاج إعادة تدريب باستخدام هذا النظام.

---

## 명령ات التحقق السريعة

```bash
# التحقق من جميع النماذج
python tools/yemen_train.py validate --models-dir models

# عرض помощи كاملة
python tools/yemen_train.py --help

# تشغيل دفتر Colab
colab exec NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb
```

---

## دعم واستكشاف الأخطاء

| المشكلة | الحل |
|---------|------|
| `No verified detector is available` | تأكد من وجود `detector.pt` أو `detector_best.pt` في `models/` ومن تطابق SHA-256 مع manifest |
| `ReID checkpoint is not a valid ZIP` | أعد تصدير نموذج ReID أو درّب جديداً باستخدام `--stage giant-reid` |
| `CUDA out of memory` | خفض `--batch` أو استخدم `--tier S` |
| نموذج لا يُرقى | راجع بوابات القبول في `evaluate_and_promote.py` وضبط العتبات حسب بياناتك |