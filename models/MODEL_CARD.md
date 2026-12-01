# YemenVision — بطاقة النموذج (smoke / 20261128T121533Z)
**الاستخدام المقصود:** مساعدة رجال الأمن على تتبّع المركبات والبحث عنها (لوحة/مظهر/فئة) عبر كاميرات متعددة. **لا يتعرّف على الأشخاص.**
**البوابات:** {"reid": "pass", "vehicle_class": "NOT_EVALUATED", "vehicle_type": "pass", "make_model": "NOT_EVALUATED", "plate_ocr": "NOT_EVALUATED", "detector": "WARN_low_mAP50"}
**الجرد:** {"detection": {"train": 950, "val": 800, "user_test": 0}, "plate_det": {"train": 225, "val": 25}, "reid": {"veri776_kaggle/gallery": 2478, "veri776_kaggle/query": 344, "veri776_kaggle/train": 3152}, "type_crops": {"car": 60, "truck": 60, "bicycle": 60, "motorcycle": 60, "bus": 60, "three_wheeler": 60, "van": 60, "pickup": 60, "minibus": 6}, "ocr_real": 0, "ocr_synth": 1500}
**تراخيص المصادر (راجعها قبل النشر الرسمي):** {"coco_vehicles": "CC BY 4.0 (التسميات) — صور Flickr بتراخيص متنوعة", "openimages_vehicles": "CC BY 4.0 (التسميات)", "openimages_plates": "CC BY 4.0 (التسميات)", "road_vehicles_kaggle": "راجع صفحة المجموعة", "veri776_kaggle": "VeRi-776: بحثي غير تجاري — راجع شروط المصدر"}
**قيود:** الأرقام قيست على اختبارات منفصلة؛ NOT_EVALUATED = لم يُقَس. أداؤه على كاميراتك يتطلب بياناتك. أوزان Ultralytics بترخيص AGPL-3.0.
**الخصوصية:** اللوحات مُجزَّأة، وكل بحث يُسجَّل في audit_log.jsonl؛ قيّد الوصول ووثّق الأساس القانوني لكل استعلام.
