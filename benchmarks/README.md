# Benchmark مبدئي

هذا Benchmark مستقل داخل `benchmarks/` ولا يغيّر مسار الإنتاج. الغرض هو إنشاء خط قياس قابل للتكرار قبل إدخال فيديوهات حقيقية أو نماذج كبيرة.

## التشغيل السريع

من جذر المشروع:

```bash
python benchmarks/run_benchmark.py --scenario benchmarks/scenarios/synthetic_cpu.json
```

أو بدون ملف سيناريو:

```bash
python benchmarks/run_benchmark.py --frames 120 --warmup 10 --repeats 3
```

المخرجات الافتراضية تُحفظ في `benchmarks/results/` بصيغتي JSON وCSV. استخدم `--output` لتحديد اسم ملف JSON؛ ينشئ البرنامج CSV بنفس الاسم.

> هذا الإصدار يقيس **مساراً اصطناعياً صغيراً** (synthetic workload)، ولا يدّعي أنه قياس دقة detector أو جودة tracker. لا يحتاج إلى فيديو، OpenCV، PyTorch، أو تنزيل أوزان. يمكن تشغيله على جهاز جديد مع NumPy فقط.

## ما الذي يقاس؟

لكل إطار تُقاس مراحل مستقلة: `decode` (توليد إطار اصطناعي)، `preprocess`، `detection`، `tracking`، `ocr` (اختياري)، `reid` (اختياري)، `encode`، و`db` (تسلسل حدث في الذاكرة). كما يسجل `total` وFPS وP50/P95/P99، وبيانات الجهاز وإصدارات Python/NumPy. قياسات GPU/VRAM اختيارية ولا تتطلب PyTorch.

النتيجة تحتوي على `workload.kind=synthetic` حتى لا تختلط مع baseline إنتاجي. تكرار التشغيل قابل للمقارنة عبر تثبيت `seed`، السيناريو، وعدد الإطارات، مع إبقاء `environment` للمراجعة.

## السيناريوهات

- `scenarios/synthetic_cpu.json`: إعداد صغير سريع، 120 إطاراً، OCR/ReID معطلان.
- لتقدير كلفة OCR/ReID شغّل:

```bash
python benchmarks/run_benchmark.py --scenario benchmarks/scenarios/synthetic_cpu.json --ocr --reid --frames 60
```

لا تُحفظ الإطارات أو crops أو أوزان في النتائج. لا تُعدّل `baseline.json` يدوياً؛ بعد اعتماد بيئة ثابتة يُنسخ JSON الناتج إلى baseline بواسطة المراجع، مع توثيق الأمر والآلة.

## Benchmark الإنتاجي الحقيقي

بعد توفير فيديو قصير مرخّص خارج المستودع، شغّل:

```powershell
python benchmarks/run_real_benchmark.py C:\path\to\authorized_video.mp4 --frames 120 --stride 1 --output benchmarks/results/real.json
```

ولتقييم ReID الحقيقي:

```powershell
python benchmarks/run_real_benchmark.py C:\path\to\authorized_video.mp4 --with-reid --no-flip-tta --output benchmarks/results/real_reid.json
```

هذا المسار يستخدم `ModelRegistry` بوضع `trusted_models_only=True`، ويشترط أن يكون detector مطابقاً للـ manifest. لا ينسخ الفيديو إلى المستودع، ويحفظ فقط تقرير القياس ومخرجات الـ pipeline في مجلد النتائج. الحقل `baseline_eligible` يبقى `false` إذا لم تتم معالجة أي إطار فعلي، لمنع اعتماد فيديو smoke فارغ كخط أساس.

## حدود ومخاطر معروفة

1. الحمل الاصطناعي لا يمثل توزيع الإطارات، زمن OpenCV/FFmpeg، أو سلوك Ultralytics/Tracker/ReID الحقيقي.
2. `db` يقيس serialization فقط وليس latency قاعدة SQLite/PostgreSQL أو commit/queue.
3. OCR وReID هنا بدائل deterministic صغيرة؛ لا تستخدم الأرقام لقبول جودة أو دقة نموذج.
4. قياس الموارد process-level اختياري؛ عند غياب `psutil` تظهر القيم `null`.
5. تشغيل benchmark على جهاز مشغول أو مع اختلاف BLAS/NumPy يقلل قابلية المقارنة؛ شغّل warmup وكرّر القياس وسجّل ملف JSON كاملاً.
6. لا توجد حالياً ground truth أو مقاييس mAP/IDF1/HOTA؛ يجب إضافة سيناريو بيانات صغيرة مرخّصة لاحقاً، دون إدخال فيديوهات كبيرة إلى المستودع.
