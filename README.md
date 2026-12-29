# Plant Disease Classification (YOLO11l-cls → LiteRT / TFLite)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahaAlasri/plant-disease-ai/blob/main/train_plant_disease.ipynb)

A clean, production-grade Machine Learning training project for classifying plant leaf diseases using **Ultralytics YOLO11 Large (`yolo11l-cls`)** on the [PlantVillage (`emmarex/plantdisease`)](https://www.kaggle.com/datasets/emmarex/plantdisease) dataset, exporting a **LiteRT FP32** (`.tflite`) model (`best.tflite`) and ordered `labels.txt` archive.

## Project Structure

```text
plant_disease_ai/
├── train_plant_disease.ipynb   # End-to-end Google Colab training & export notebook
├── requirements.txt            # Python dependencies
└── README.md                   # Colab setup and usage guide
```

## Running on Google Colab (T4 GPU)

1. **Open Google Colab:** Go to [colab.research.google.com](https://colab.research.google.com/), select **File → Upload notebook**, and upload `train_plant_disease.ipynb` (or open it directly from GitHub / Google Drive).
2. **Enable T4 GPU:** Navigate to **Runtime → Change runtime type**, set **Hardware accelerator** to **T4 GPU**, and click **Save**.
3. **Run the Pipeline:** Click **Runtime → Run all** (or execute each cell sequentially from top to bottom).
   - *Kaggle note:* `kagglehub.dataset_download("emmarex/plantdisease")` downloads the public dataset automatically. If prompted for Kaggle credentials, provide your `kaggle.json` API token or set `KAGGLE_USERNAME` / `KAGGLE_KEY` in Colab Secrets.
4. **Download Artifacts:** At the end of the notebook, `/content/export_model.zip` is generated and downloaded automatically. You can also set `COPY_TO_DRIVE = True` in the optional final cell to save a copy to Google Drive.

## Pipeline Overview

| Stage | Description |
| :--- | :--- |
| **1. Setup & GPU Check** | Installs `ultralytics` and `kagglehub`; verifies CUDA / T4 GPU availability. |
| **2. Download Dataset** | Downloads `emmarex/plantdisease` via `kagglehub`. |
| **3. Inspect & Clean Data** | Auto-detects the class directory (handling nested `PlantVillage/` folders), skips corrupted/non-image files, and plots class counts. |
| **4. Train/Val Split** | Creates a deterministic (`seed=42`), class-stratified 80/20 split in `dataset/train` and `dataset/val`. |
| **5. Train Model** | Fine-tunes `yolo11l-cls.pt` (`imgsz=256`, `epochs=60`, `patience=15`, `batch=32` with auto-fallback to `16`, `AdamW`, `cos_lr=True`, `dropout=0.2`) with strong real-world augmentations (`randaugment`, flips, rotation, HSV jitter, random erasing). |
| **6. Evaluate & Visualize** | Evaluates `best.pt` (Top-1 & Top-5 accuracy), displays `results.png` and confusion matrix, and runs sanity-check predictions on 5 random validation images. |
| **7. Export & Package** | Exports `best.pt` to FP32 LiteRT (`format="litert"`), writes index-aligned `labels.txt` (`0..N-1`), packages `best.tflite` + `labels.txt` into `/content/export_model.zip`, and downloads/backs up to Drive. |

## Output Artifacts

`export_model.zip` contains:
- `best.tflite` — LiteRT FP32 classification model (`256×256` input).
- `labels.txt` — One class name per line matching the exact `model.names` index order (`0` to `N-1`).
