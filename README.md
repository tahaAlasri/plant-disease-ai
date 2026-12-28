# Plant Disease Classification (YOLO11-cls → TFLite FP16)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahaAlasri/plant-disease-ai/blob/main/train_plant_disease.ipynb)

A clean, ready-to-run Machine Learning training project for classifying plant leaf diseases using **Ultralytics YOLO11 (`yolo11n-cls`)** on the [PlantVillage (`emmarex/plantdisease`)](https://www.kaggle.com/datasets/emmarex/plantdisease) dataset, exporting a quantized **FP16 TFLite** model (`best_float16.tflite`) and ordered `labels.txt` archive.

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
| **5. Train Model** | Fine-tunes `yolo11n-cls.pt` (`imgsz=224`, `epochs=30`, `patience=10`, `batch=32`) with flips, HSV/brightness, random resized crops, and random erasing augmentations. |
| **6. Evaluate & Visualize** | Evaluates `best.pt` (Top-1 & Top-5 accuracy), displays `results.png` and confusion matrix, and runs sanity-check predictions on 5 random validation images. |
| **7. Export & Package** | Exports `best.pt` to FP16 TFLite, writes index-aligned `labels.txt` (`0..N-1`), packages both into `/content/export_model.zip`, and downloads/backs up to Drive. |

## Output Artifacts

`export_model.zip` contains:
- `best_float16.tflite` — FP16 TFLite classification model (`224×224` input).
- `labels.txt` — One class name per line matching the exact `model.names` index order (`0` to `N-1`).
