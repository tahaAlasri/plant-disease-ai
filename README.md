# Plant Disease Classification (YOLO11m-cls + Drive Auto-Resume → LiteRT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tahaAlasri/plant-disease-ai/blob/main/train_plant_disease.ipynb)

A production-grade Machine Learning training project for classifying plant leaf diseases using **Ultralytics YOLO11 Medium (`yolo11m-cls`)** on the [PlantVillage (`emmarex/plantdisease`)](https://www.kaggle.com/datasets/emmarex/plantdisease) dataset, featuring **Google Drive checkpoint auto-saving & auto-resuming**, **post-training error analysis**, and **LiteRT FP32** (`.tflite`) export (`best.tflite` + `labels.txt`).

## Project Structure

```text
plant_disease_ai/
├── train_plant_disease.ipynb   # End-to-end Google Colab training, analysis & export notebook
├── requirements.txt            # Python dependencies
└── README.md                   # Colab setup and usage guide
```

## Running on Google Colab (T4 GPU)

1. **Open Google Colab:** Click the **Open in Colab** badge above (or upload `train_plant_disease.ipynb` to [colab.research.google.com](https://colab.research.google.com/)).
2. **Enable T4 GPU:** Navigate to **Runtime → Change runtime type**, set **Hardware accelerator** to **T4 GPU**, and click **Save**.
3. **Run the Pipeline:** Click **Runtime → Run all** (or execute cells sequentially).
   - **Google Drive Auto-Resume:** When prompted, authorize Google Drive access. Checkpoints are saved every epoch to `/content/drive/MyDrive/plant_disease_runs/yolo11m_cls`. If Colab disconnects, simply re-run the notebook — it automatically detects `last.pt` and resumes from the last saved epoch.
   - *Kaggle note:* `kagglehub.dataset_download("emmarex/plantdisease")` downloads the public dataset automatically. If prompted for Kaggle credentials, provide your `kaggle.json` API token or set `KAGGLE_USERNAME` / `KAGGLE_KEY` in Colab Secrets.
4. **Collect Exported Model:** At the end of the pipeline, `export_model.zip` is permanently saved to `/content/drive/MyDrive/plant_disease_runs/export_model.zip` and also offered for direct browser download.

## Pipeline Overview

| Stage | Description |
| :--- | :--- |
| **1. Setup, GPU & Drive Mount** | Installs/upgrades `ultralytics` and `kagglehub`, verifies CUDA / T4 GPU, and mounts Google Drive (`/content/drive/MyDrive/plant_disease_runs/yolo11m_cls`). |
| **2. Download Dataset** | Downloads `emmarex/plantdisease` via `kagglehub`. |
| **3. Inspect & Clean Data** | Auto-detects the class directory (handling nested `PlantVillage/` folders), skips corrupted/non-image files, and plots class counts. |
| **4. Train/Val Split** | Creates a deterministic (`seed=42`), class-stratified 80/20 split in `dataset/train` and `dataset/val`. |
| **5. Train Model (Auto-Resume)** | Resumes automatically from `last.pt` on Drive if unfinished, or trains `yolo11m-cls.pt` (`imgsz=256`, `epochs=50`, `patience=12`, `batch=32`, `AdamW`, `cos_lr=True`, `dropout=0.2`, `label_smoothing=0.1`) with strong real-world augmentations (`randaugment`, flips, rotation, HSV jitter, random erasing). |
| **6. Post-Training Error Analysis** | Evaluates `best.pt` (Top-1 & Top-5 accuracy), displays `results.png` and confusion matrix, prints the **top 5 most confused class pairs**, and sanity-checks 5 random validation images. |
| **7. LiteRT Export & Drive Backup** | Exports `best.pt` to FP32 LiteRT (`format="litert", imgsz=256`), writes index-aligned `labels.txt` (`0..N-1`), and saves `export_model.zip` permanently to `/content/drive/MyDrive/plant_disease_runs/export_model.zip`. |

## Output Artifacts

`/content/drive/MyDrive/plant_disease_runs/export_model.zip` contains:
- `best.tflite` — LiteRT FP32 classification model (`256×256` input).
- `labels.txt` — One class name per line matching the exact `model.names` index order (`0` to `N-1`).
