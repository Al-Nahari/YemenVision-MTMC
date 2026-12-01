# دليل التنفيذ — تطوير النماذج عبر Google Colab CLI

هذا الدليل يوضح كيف تُنفذ كل شيء بدقة وبطريقة احترافية باستخدام `google-colab-cli`.

---

## 1. التثبيت والمصادقة (مرة واحدة فقط)

```bash
# تثبيت أداة Colab CLI
pip install google-colab-cli

# المصادقة مع جوجل (تُفتح صفحة في المتصفح)
colab auth
```

---

## 2. تشغيل التطوير الكامل عبر Colab CLI

### خيار أ: ملف شل (Linux/Mac)

```bash
cd C:\Users\M_AK_Nahari\Desktop\computer_vision
bash run_colab_cli.sh
```

### خيار ب: ملف دُفعة (Windows)

```cmd
cd C:\Users\M_AK_Nahari\Desktop\computer_vision
run_colab_cli.bat
```

### خيار ج: أمر مباشر

```bash
cd C:\Users\M_AK_Nahari\Desktop\computer_vision
colab exec NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb
```

---

## 3. التشغيل المحلي (للاختبار والتطوير)

```bash
# التحقق من النماذج الحالية
python tools/yemen_train.py validate --models-dir models

# تدريب الكاشف
python tools/yemen_train.py detector --data ./data/vehicle_crops --output runs/detector --promote

# تدريب ReID العملاق
python tools/yemen_train.py giant-reid --data ./data/yemen_reid_ids --output runs/reid --tier XL --promote

# تصنيف المركبات
python tools/yemen_train.py vehicle-cls --data ./data/vehicle_class_crops --output runs/vehicle --promote

# OCR اللوحات
python tools/yemen_train.py plate-ocr --labels-csv ./data/plates/labels.csv --images-dir ./data/plates/images --output runs/plate --promote

# MTMC
python tools/yemen_train.py mtmc --videos ./data/mtmc_videos --output runs/mtmc --detector models/detector.pt

# التقييم والترقية النهائية
python tools/yemen_train.py evaluate --detector-run runs/detector --reid-run runs/reid --vehicle-run runs/vehicle --ocr-run runs/plate --models-dir models --promote

# تنفيذ جميع المراحل تلقائياً
python run_local_training.py --stage all
```

---

## 4. مراحل الدفتر (12 مرحلة)

| الخلية | المرحلة | الوصف |
|--------|---------|------|
| 1 | إعداد البيئة | مصادقة Colab، تحديد المسارات، توثيق GPU |
| 2 | تثبيت الاعتمادات | تثبيت الناقص فقط (ultralytics, torch, timm, open_clip...) |
| 3 | الإعدادات | جميع المعايير قابلة للتعديل عبر متغيرات البيئة |
| 4 | جرد البيانات | فهرسة SHA256، كشف التالف والمكرر، دعم عشرات GB |
| 5 | تدريب الكاشف | YOLO11 مع استئناف من نقاط تفتيش |
| 6 | المُرمِّز العملاق | DINOv2-giant + OpenCLIP bigG (+ EVA02) |
| 7 | تدريب ReID | ID + Triplet + Circle، تقييم mAP/CMC |
| 8 | تصنيف المركبات | تاكسي / هايلكس / دايو … مع رفض "غير معروف" |
| 9 | OCR اللوحات | CRNN-CTC مع مقارنة بـ EasyOCR |
| 10 | MTMC | تتبع متعدد الكاميرات مع ربط هرمي |
| 11 | بوابات القبول | mAP، Rank-1، دقة التصنيف، مطابقة اللوحات |
| 12 | اختبار نهائي | تحميل النموذج المرقّى والتحقق من الاستنتاج |

---

## 5. بوابات القبول قبل اعتماد أي نموذج

| المكون | المقياس | الحد الأدنى |
|--------|---------|-----------|
| كاشف المركبات | mAP50 | ≥ 0.50 |
| كاشف المركبات | mAP50-95 | ≥ 0.30 |
| كاشف المركبات | Precision | ≥ 0.50 |
| كاشف المركبات | Recall | ≥ 0.40 |
| ReID العملاق | mAP | ≥ 0.60 |
| ReID العملاق | Rank-1 | ≥ 0.50 |
| ReID العملاق | mAP CI lower | ≥ 0.50 |
| تصنيف المركبات | Top-1 | ≥ 0.70 |
| تصنيف المركبات | Top-1 (with reject) | ≥ 0.75 |
| OCR اللوحات | CER | ≤ 0.20 |
| OCR اللوحات | Exact match | ≥ 0.80 |

---

## 6. متغيرات البيئة القابلة للتعديل

```bash
export YV_TIER=XL              # S, L, XL, XXL
export YV_FP16=1               # تفعيل الدقة المختلطة
export YV_RESUME=1             # استئناف من نقاط تفتيش
export YV_PROMOTE=1            # ترقية النماذج الناجحة تلقائياً
export YV_MIN_REID_MAP=0.60    # الحد الأدنى لقبول ReID mAP
export YV_MIN_VEH_TOP1=0.70    # الحد الأدنى لقبول دقة التصنيف
export YV_MIN_PLATE_EXACT=0.80 # الحد الأدنى لقبول مطابقة اللوحات
```

---

## 7. هيكل المخرجات النهائية

```
models/
├── detector.pt              # الكاشف المعتمد (موقع بـ SHA256)
├── giant_reid.pt            # المُرمِّز العملاق المعتمد
├── vehicle_classifier.pt    # clasificador المعتمد
├── plate_ocr.pt             # قارئ اللوحات المعتمد
├── manifest.json            # سجل جميع النماذج مع بصمات SHA256
└── production_manifest.json # سجل الإنتاج مع حالة البوابات

runs/
├── detector/
├── giant_reid/
├── vehicle_classifier/
├── plate_ocr/
└── mtmc/

Google Drive:
├── YemenVision_MTMC/
│   ├── runs/<RUN_ID>/       # نتائج كل تشغيل
│   ├── final_models/        # النماذج النهائية المعتمدة
│   └── data/                # البيانات الضخمة (عشرات GB)
```

---

## 8. 명령ات التحقق السريعة

```bash
# التحقق من جميع النماذج
python tools/yemen_train.py validate --models-dir models --json

# عرض المساعدة الكاملة
python tools/yemen_train.py --help

# تشغيل دفتر Colab
colab exec NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb

# تنفيذ جميع المراحل محلياً
python run_local_training.py --stage all
```

---

## 9. تحذيرات هامة

1. **البيانات هي الحكم:** النظام يُعلن `NOT_EVALUATED` لأي مكون لا توجد له بيانات كافية، ولا يخترع مقاييس.
2. **المراجع (Licenses):** Ultralytics/YOLO برخصة AGPL-3.0؛ أوزان OpenCLIP/DINOv2/EVA02 لكل منها رخصتها — راجعها قبل الاستخدام التجاري.
3. **خصوصية اللوحات:** اللوحات تُماسح وتُ хеش، وكل عملية تُسجل في سجل التدقيق.
4. **ReID الحالي:** النماذج الموجودة (`reid_best.pt` تالف، `reid_0.pt` هندسته غير مدعومة) تحتاج إعادة تدريب باستخدام هذا النظام.

---

## 10. استكشاف الأخطاء

| المشكلة | الحل |
|---------|------|
| `No verified detector is available` | تأكد من وجود `detector.pt` في `models/` ومن تطابق SHA-256 مع manifest |
| `ReID checkpoint is not a valid ZIP` | درّب نموذج ReID جديد باستخدام `--stage giant-reid` |
| `CUDA out of memory` | خفض `--batch` أو استخدم `--tier S` |
| نموذج لا يُرقى | راجع بوابات القبول في `evaluate_and_promote.py` |

---

## ✅状态 الحالي

- **الكاشف (detector):** صالح ومُحمّل بنجاح
- **كاشف اللوحات:** صالح
- **قارئ اللوحات:** صالح مع تحذير
- **ReID:** يحتاج تدريب باستخدام `giant-reid`
- **تصنيف المركبات:** يحتاج تدريب باستخدام `vehicle-cls`
- **النظام completo:** جاهز للتنفيذ عبر `google-colab-cli`