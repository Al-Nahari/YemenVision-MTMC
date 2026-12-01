# دليل تشغيل دفتر YemenVision في متصفح Google Colab

هذا الدليل يوضح الخطوات الدقيقة لتشغيل التدريب الاحترافي مباشرة في متصفح Google Colab، مع حفظ كل شيء في جوجل درايف.

---

## الخطوة 1: مصادر الإنترنت والبيانات

الدفتر لا يخترع روابط أو يستخدم بيانات غير مرخصة. قبل التشغيل اختر مصادر عامة مسموحة، ثم عرّفها في Colab Secrets/Environment:

```text
KAGGLE_USERNAME=...
KAGGLE_KEY=...
KAGGLE_DATASETS=owner/vehicle-dataset,owner/reid-dataset
HF_DATASETS=org/dataset-name
YV_REPO_URL=https://github.com/<your-org>/<your-repo>.git
```

لروابط HTTP المباشرة، انسخ `configs/colab_assets.example.json` إلى
`configs/colab_assets.json` واستبدل الرابط التجريبي برابط حقيقي مرخص، وأضف
`data_target` عند الحاجة. يدعم الدفتر الاستئناف والتحقق SHA256.

البيانات التي ينزلها الدفتر تُحفظ أولاً في `/content/stage_work/internet_assets`
ثم تُفك إلى `/content/stage_work/data` للتدريب، وليس إلى Google Drive.

```text
/content/stage_work/data/

```

> ملاحظة: لا توجد مجموعة بيانات واحدة قانونية تحتوي كل الكشف وReID وOCR وMTMC. يجب تحديد مصادر كل مكوّن، وقد تتطلب Kaggle/HuggingFace مصادقة وشروط ترخيص منفصلة.
Google Drive/MyDrive/YemenVision_MTMC/data/
├── vehicle_class_crops/     # صور مركبات مصنفة
├── yemen_reid_ids/          # معرّفات مركبات يمنية
├── plates/
│   ├── images/
│   └── labels.csv
└── mtmc_videos/             # فيديوهات الكاميرات
```

> يمكنك رفع البيانات عبر واجهة درايف في المتصفح، أو باستخدام `google-colab-cli` من سطر الأوامر.

---

## الخطوة 2: فتح الدفتر في Colab

1. اذهب إلى [colab.research.google.com](https://colab.research.google.com)
2. اضغط على **File → Open notebook**
3. اختر **Upload** ورفع الملف:
   ```
   NoteBooks/YemenVision_MTMC_Giant_Colab_CLI.ipynb
   ```
   من مجلد المشروع: `C:\Users\M_AK_Nahari\Desktop\computer_vision`

---

## الخطوة 3: تفعيل GPU (مهم جداً للتدريب المكثف)

1. اضغط على **Edit → Notebook settings**
2. في **Hardware accelerator** اختر: **GPU** (T4 أو V100)
3. اضغط **Save**

---

## الخطوة 4: تشغيل جميع الخلايا

1. اضغط على **Runtime → Run all** (أو Ctrl+F9)
2. سيقوم الدفتر تلقائياً بـ:
   - ربط جوجل درايف
   - تنزيل البيانات من الإنترنت إلى `/content`
   - تنزيل أوزان DINOv2/OpenCLIP/EVA02 إلى كاش `/content`
   - جرد البيانات والفحص
   - تدريب الكاشف (YOLO11m)
   - بناء المُرمِّز العملاق (DINOv2-giant + OpenCLIP bigG)
   - تدريب ReID العملاق
   - تدريب تصنيف المركبات
   - تدريب OCR اللوحات
   - تشغيل MTMC (تتبع متعدد الكاميرات)
   - تطبيق بوابات القبول
   - حفظ كل شيء في درايف

---

## الخطوة 5: متابعة التقدم

- راقب مخرجات كل خلية في نافذة Colab
- جميع النماذج تُحفظ تلقائياً في:
  ```
  Google Drive/MyDrive/YemenVision_MTMC/final_models/
  ```
- تقارير التشغيل تُحفظ في:
  ```
  Google Drive/MyDrive/YemenVision_MTMC/runs/<RUN_ID>/
  ```

---

## ما سيُحفظ في جوجل درايف بعد الانتهاء

```
Google Drive/MyDrive/YemenVision_MTMC/
├── data/                          # (اختياري) بيانات مرجعية؛ التدريب يتم من /content
├── runs/
│   └── <RUN_ID>/
│       ├── inventory.json
│       ├── final_report.json
│       └── ... (نتائج كل مرحلة)
├── final_models/
│   ├── detector.pt                # الكاشف المعتمد (موقع SHA256)
│   ├── giant_reid.pt              # ReID العملاق المعتمد
│   ├── vehicle_classifier.pt      # تصنيف المركبات المعتمد
│   ├── plate_ocr.pt               # Cارئ اللوحات المعتمد
│   ├── manifest.json              # سجل جميع النماذج مع البصمات
│   ├── production_manifest.json   # سجل الإنتاج مع حالة البوابات
│   └── report_<RUN_ID>.json       # تقرير التشغيل الكامل
└── models/                        # نسخة من مجلد models في المشروع
```

---

## بوابات القبول (قبل اعتماد أي نموذج)

| المكون | المقياس | الحد الأدنى |
|--------|---------|-----------|
| كاشف المركبات | mAP50 | ≥ 0.50 |
| كاشف المركبات | mAP50-95 | ≥ 0.30 |
| كاشف المركبات | Precision | ≥ 0.50 |
| كاشف المركبات | Recall | ≥ 0.40 |
| ReID العملاق | mAP | ≥ 0.60 |
| ReID العملاق | Rank-1 | ≥ 0.50 |
| تصنيف المركبات | Top-1 | ≥ 0.70 |
| OCR اللوحات | CER | ≤ 0.20 |
| OCR اللوحات | Exact match | ≥ 0.80 |

أي نموذج لا يجتاز بوابته سيُعرض كـ `NOT_EVALUATED` أو `FAIL` ولن يُعتمد.

---

## إذا توقف الدفتر أو انقطع الاتصال

يمكنك استئناف التشغيل من حيث توقفت:
- الدفتر يدعم `--resume` تلقائياً لنقاط تفتيش التدريب
- 모든 المخرجات محفوظة في درايف، فلا تضيع أي progress
- فقط افتح الدفتر مرة أخرى وشغّل الخلايا من حيث توقفت

---

## الدعم

إذا واجهت أي خطأ، انسخ نص الخطأ وأرسله لي لإصلاحه فوراً.
