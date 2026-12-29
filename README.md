[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahaAlasri/plant-disease-ai/blob/main/train_plant_disease.ipynb)

**[English](#english)** | **[العربية](#العربية)**

---

# English

## Plant Disease Classification (`YOLO11m-cls` → `LiteRT`)

A production-grade Machine Learning training pipeline for classifying plant leaf diseases using **Ultralytics YOLO11 Medium (`yolo11m-cls.pt`)** on Google Colab. The pipeline is built to produce a fast, high-accuracy **LiteRT (`.tflite`)** model ready for **offline on-device inference** (mobile and edge devices without requiring internet connectivity), with automatic Google Drive checkpoint persistence, seamless auto-resume, and post-training error analysis.

### Project Structure

```text
plant_disease_ai/
├── train_plant_disease.ipynb   # End-to-end Google Colab training, analysis & LiteRT export notebook
├── requirements.txt            # Python dependencies
├── .gitignore                  # Ignores caches, datasets, runs, weights, and archives
└── README.md                   # Bilingual documentation (English / Arabic)
```

### Dataset Details

- **Source:** [`emmarex/plantdisease`](https://www.kaggle.com/datasets/emmarex/plantdisease) (PlantVillage), downloaded automatically via `kagglehub`.
- **Classes:** **15 classes** covering healthy and diseased leaves across **Tomato**, **Potato**, and **Pepper Bell**.
- **Automatic Cleaning:** Detects the true class root directory (handling nested or duplicate `PlantVillage/` folders) and validates every image with Pillow, skipping corrupted or non-image files.
- **Train/Validation Split:** Deterministic, class-stratified **80% train / 20% validation** split (`SEED = 42`) saved to `dataset/train` and `dataset/val`, ensuring resumed runs rebuild the exact same split.

### Model & Training Setup

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| **Architecture** | `yolo11m-cls.pt` | Optimal balance between high accuracy and mobile inference speed |
| **Image Size** | `imgsz=256` | Captures finer leaf lesion and discoloration details |
| **Epochs / Patience** | `epochs=50`, `patience=12` | Full convergence with early stopping |
| **Batch Size** | `batch=32` (`amp=True`) | Automatic CUDA OOM fallback to `batch=16` for T4 GPU stability |
| **Optimizer & LR** | `optimizer="AdamW"`, `cos_lr=True` | Smooth cosine-annealed convergence |
| **Regularization** | `dropout=0.2`, `label_smoothing=0.1` | Reduces overfitting and prevents overconfident wrong predictions |
| **Augmentations** | `auto_augment="randaugment"`, `erasing=0.2`, `fliplr=0.5`, `flipud=0.2`, `degrees=15.0`, `hsv_h=0.015`, `hsv_s=0.6`, `hsv_v=0.4` | Real-world lighting, orientation, and occlusion robustness |

### Google Drive Auto-Save & Automatic Resume

- The notebook mounts Google Drive at `/content/drive` and writes every epoch directly to:
  ```text
  /content/drive/MyDrive/plant_disease_runs/yolo11m_cls/
  ```
- Before starting training, the notebook automatically inspects `/content/drive/MyDrive/plant_disease_runs/yolo11m_cls/weights/last.pt`:
  - **Unfinished checkpoint found:** Automatically resumes training via `YOLO(last_pt).train(resume=True)` so no progress is lost after a Colab timeout or disconnect.
  - **Training already completed:** Skips redundant retraining and reuses the saved `best.pt` directly (set `FORCE_RETRAIN = True` in Step 5 to train again from scratch).
  - **No checkpoint found:** Starts fresh training from `yolo11m-cls.pt`.

### Step-by-Step Usage on Google Colab (T4 GPU)

1. **Open the Notebook:** Click the **Open in Colab** badge at the top of this page.
2. **Select T4 GPU:** Go to **Runtime → Change runtime type**, set **Hardware accelerator** to **T4 GPU**, and click **Save**.
3. **Run All Cells:** Click **Runtime → Run all** (or execute each cell in order).
   - Authorize **Google Drive** when prompted so checkpoints and exported artifacts are persisted automatically.
   - *Kaggle note:* `emmarex/plantdisease` is public and downloads via `kagglehub`. If Kaggle prompts for authentication, provide your `kaggle.json` API token or configure `KAGGLE_USERNAME` and `KAGGLE_KEY` in Colab Secrets.
4. **Review Error Analysis:** After training finishes, inspect the **Top-1 / Top-5 validation accuracy**, training curves (`results.png`), validation confusion matrix, **top 5 most confused class pairs**, and 5 random validation image sanity checks.
5. **Collect Exported Model:** Download `export_model.zip` directly from Colab or retrieve the permanent backup from Google Drive.

### Exported LiteRT Artifacts

`best.pt` is exported using Ultralytics 8.4+ LiteRT (`format="litert"`, `imgsz=256`, **FP32**) and permanently backed up inside `/content/drive/MyDrive/plant_disease_runs/`:

- `best.tflite` — FP32 LiteRT classification model (`256×256` RGB input) ready for offline mobile/edge inference.
- `labels.txt` — Plain-text class list with one class name per line matching the exact `model.names` index order (`0` to `N-1`).
- `export_model.zip` — Packaged archive containing `best.tflite` and `labels.txt`, permanently saved at:
  ```text
  /content/drive/MyDrive/plant_disease_runs/export_model.zip
  ```

---

# العربية

<div dir="rtl">

## تصنيف أمراض النباتات (`YOLO11m-cls` ← `LiteRT`)

خط تدريب احترافي ومتكامل لتصنيف أمراض أوراق النباتات باستخدام نموذج **Ultralytics YOLO11 Medium (`yolo11m-cls.pt`)** على **Google Colab**. يهدف المشروع إلى بناء نموذج **LiteRT (`.tflite`)** عالي الدقة وسريع الأداء وجاهز للعمل **بدون إنترنت (Offline)** على الهواتف الذكية والأجهزة الطرفية، مع حفظ تلقائي لنقاط التدريب على **Google Drive** واستكمال تلقائي عند الانقطاع، إضافةً إلى تحليل أخطاء شامل بعد التدريب.

### هيكل المشروع

</div>

```text
plant_disease_ai/
├── train_plant_disease.ipynb   # الدفتر الكامل للتدريب والتحليل والتصدير على Google Colab
├── requirements.txt            # المكتبات المطلوبة
├── .gitignore                  # استبعاد الملفات المؤقتة والبيانات والأوزان والأرشيفات
└── README.md                   # التوثيق الثنائي اللغة (العربية / الإنجليزية)
```

<div dir="rtl">

### تفاصيل مجموعة البيانات

- **المصدر:** مجموعة بيانات [`emmarex/plantdisease`](https://www.kaggle.com/datasets/emmarex/plantdisease) (PlantVillage)، ويتم تنزيلها تلقائياً عبر `kagglehub`.
- **الفئات:** **15 فئة** تغطي الأوراق السليمة والمصابة لمحاصيل **الطماطم (Tomato)** و**البطاطس (Potato)** و**الفلفل الحلو (Pepper Bell)**.
- **التنظيف والفحص التلقائي:** يكتشف الدفتر مجلد الفئات الفعلي تلقائياً (مع معالجة المجلدات المتداخلة أو المكررة مثل `PlantVillage/`) ويتحقق من سلامة كل صورة عبر Pillow لاستبعاد الملفات التالفة أو غير الصورية.
- **تقسيم التدريب والتحقق:** تقسيم طبقي متوازن بنسبة **80% للتدريب و20% للتحقق** باستخدام بذرة عشوائية ثابتة (`SEED = 42`) داخل `dataset/train` و`dataset/val`، مما يضمن تطابق التقسيم تماماً عند استئناف التدريب بعد أي انقطاع.

### النموذج وإعدادات التدريب

| الإعداد | القيمة | الدور |
| --- | --- | --- |
| **معمارية النموذج** | `yolo11m-cls.pt` | أفضل توازن بين الدقة العالية وسرعة الاستدلال على الأجهزة المحمولة |
| **أبعاد الصورة** | `imgsz=256` | دقة أعلى لالتقاط التفاصيل الدقيقة لبقع وآفات الأوراق |
| **عدد الدورات والتوقف المبكر** | `epochs=50`, `patience=12` | تدريب كافٍ للتقارب مع إيقاف مبكر عند ثبات الأداء |
| **حجم الدفعة** | `batch=32` (`amp=True`) | تراجع تلقائي إلى `batch=16` عند امتلاء ذاكرة بطاقة T4 |
| **المُحسِّن وجدولة التعلّم** | `optimizer="AdamW"`, `cos_lr=True` | تقارب أكثر استقراراً بجدولة جيب التمام (Cosine LR) |
| **التنظيم ومنع الإفراط** | `dropout=0.2`, `label_smoothing=0.1` | الحد من فرط التخصيص (Overfitting) وتقليل التنبؤات الخاطئة مفرطة الثقة |
| **تعزيز البيانات** | `auto_augment="randaugment"`, `erasing=0.2`, `fliplr=0.5`, `flipud=0.2`, `degrees=15.0`, `hsv_h=0.015`, `hsv_s=0.6`, `hsv_v=0.4` | محاكاة ظروف التصوير الواقعية من إضاءة وزوايا وحجب جزئي |

### الحفظ التلقائي والاستكمال عبر Google Drive

- يقوم الدفتر بربط **Google Drive** على المسار `/content/drive` وحفظ جميع مخرجات التدريب بعد كل دورة مباشرةً داخل:

</div>

```text
/content/drive/MyDrive/plant_disease_runs/yolo11m_cls/
```

<div dir="rtl">

- قبل بدء التدريب، يتحقق الدفتر تلقائياً من وجود الملف `/content/drive/MyDrive/plant_disease_runs/yolo11m_cls/weights/last.pt`:
  - **عند وجود تدريب غير مكتمل:** يُستأنف التدريب تلقائياً عبر `YOLO(last_pt).train(resume=True)` لضمان عدم ضياع أي تقدم عند انقطاع جلسة Colab.
  - **عند اكتمال التدريب مسبقاً:** يتجاوز إعادة التدريب ويعتمد أوزان `best.pt` المحفوظة مباشرةً (ويمكن ضبط `FORCE_RETRAIN = True` في الخطوة الخامسة للبدء من جديد).
  - **عند عدم وجود نقطة حفظ سابقة:** يبدأ تدريباً جديداً من `yolo11m-cls.pt`.

### خطوات التشغيل على Google Colab (بطاقة T4 GPU)

1. **فتح الدفتر:** اضغط على شارة **Open in Colab** في أعلى هذه الصفحة.
2. **تفعيل بطاقة T4 GPU:** من القائمة العلوية اختر **Runtime ← Change runtime type**، ثم حدّد **T4 GPU** واضغط **Save**.
3. **تشغيل الخلايا:** اختر **Runtime ← Run all** (أو نفّذ الخلايا بالتسلسل).
   - وافق على ربط **Google Drive** عند ظهور النافذة لحفظ نقاط التدريب والملفات المصدّرة بشكل دائم.
   - *ملاحظة حول Kaggle:* يتم تنزيل مجموعة البيانات `emmarex/plantdisease` عبر `kagglehub` تلقائياً، وفي حال طلب Kaggle التوثيق أضف مفتاح `kaggle.json` أو متغيري `KAGGLE_USERNAME` و`KAGGLE_KEY` ضمن Colab Secrets.
4. **مراجعة تحليل الأخطاء:** بعد انتهاء التدريب، استعرض **دقة Top-1 وTop-5** على مجموعة التحقق، ومنحنيات التدريب (`results.png`)، ومصفوفة الالتباس، وقائمة **أكثر 5 أزواج فئات التباساً**، إضافةً إلى معاينة عشوائية لتنبؤات 5 صور تحقق.
5. **الحصول على النموذج المصدّر:** نزّل الملف `export_model.zip` مباشرةً من المتصفح أو استخدم النسخة الدائمة المحفوظة على Google Drive.

### مخرجات التصدير بصيغة LiteRT

يتم تصدير أوزان `best.pt` باستخدام **LiteRT** في Ultralytics 8.4+ عبر `format="litert"` و`imgsz=256` بدقة **FP32**، مع حفظ نسخة احتياطية دائمة داخل `/content/drive/MyDrive/plant_disease_runs/`:

- `best.tflite` — نموذج تصنيف LiteRT بدقة FP32 (مدخلات RGB بأبعاد `256×256`) جاهز للتشغيل دون إنترنت على الهواتف والأجهزة الطرفية.
- `labels.txt` — ملف نصي يحتوي على أسماء الفئات (فئة في كل سطر) مطابقة تماماً لترتيب الفهارس في `model.names` من `0` إلى `N-1`.
- `export_model.zip` — ملف مضغوط يضم `best.tflite` و`labels.txt` محفوظ بشكل دائم في المسار:

</div>

```text
/content/drive/MyDrive/plant_disease_runs/export_model.zip
```
