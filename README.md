# Pediatric Bone Age Assessment & Skeletal Maturity Monitor

Research prototype inspired by Pei et al. (2025), *Automated Bone Age Assessment and Adult Height Prediction from Pediatric Hand Radiographs via a Cascaded Deep Learning Framework*, Journal of Medical Systems 49:170. https://doi.org/10.1007/s10916-025-02306-9

## Features

- Streamlit interface for hand X-ray upload and quality diagnostics.
- RSNA-style CSV support: `id,boneage,male`; `boneage` is in months and is converted to years.
- Image ID resolution across PNG, JPG, JPEG, TIFF and WebP.
- Shared ResNet-18 multi-task model for bone-age regression and dataset-sex-label classification.
- **Unique feature 1: uncertainty-aware inference** using Monte-Carlo dropout; the displayed spread is a model-uncertainty proxy, not a calibrated confidence interval.
- **Unique feature 2: skeletal maturity trajectory monitor** with longitudinal bone-age progression and height-change tracking, storing visit metadata locally.
- Dataset audit utility to detect duplicate IDs, missing images and corrupt files.
- Batch prediction utility for test CSVs without bone-age labels.

## Setup

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset layout

```text
data/
  images/
    1377.webp
    1378.webp
    ...
  boneage-training-dataset.csv
  boneage-test-dataset.csv
```

Extract the 9.12 GB training image archive locally into `data/images/`. Do not upload patient radiographs to public GitHub. The training CSV should contain `id`, `boneage` (months), and `male`. The loader supports PNG/JPG/JPEG/TIFF/WebP and matches files by ID.

## Audit dataset before training

```bash
python -m src.validate_dataset --csv data/boneage-training-dataset.csv --image-dir data/images
```

The audit reports duplicates, missing/corrupt images and whether the data is structurally ready. It does not validate radiological labels.

## Train

```bash
python -m src.train --csv data/boneage-training-dataset.csv --image-dir data/images --epochs 25 --batch-size 16 --output artifacts/bone_age_sex_resnet18.pt
```

The training script converts bone age from months to years, optimizes Smooth-L1 regression plus a weighted binary classification loss, and reports validation MAE in years/months and sex-label accuracy. The supplied CSV does not include patient identifiers, so the default split is image-level; do not claim patient-level independence without patient IDs.

## Evaluate

Evaluation requires a labeled hold-out CSV containing bone-age and sex labels. The provided 200-row test CSV contains sex labels but no bone-age ground truth, so it cannot be used to calculate bone-age MAE/RMSE.

```bash
python -m src.evaluate --csv data/heldout-labels.csv --image-dir data/heldout-images --checkpoint artifacts/bone_age_sex_resnet18.pt
```

## Predict on the unlabeled test set

```bash
python -m src.predict --csv data/boneage-test-dataset.csv --image-dir data/test-images --checkpoint artifacts/bone_age_sex_resnet18.pt --output artifacts/test_predictions.csv
```

The output includes predicted bone age in years/months, MC-dropout spread, predicted male probability and provided sex label when present.

## Launch the app

```bash
streamlit run app.py
```

## Cascaded architecture status

`src/cascade_model.py` is still a YOLACT-inspired architecture scaffold, not a complete or trained YOLACT reproduction. It requires expert segmentation masks, boxes, bone-region grade labels, matching/post-processing and validated scoring references. The uploaded CSVs do not contain those annotations. Adult-height prediction is not implemented.

## Tests

```bash
pytest -q
```

## Limitations and safety

Educational research prototype only; not a medical device. No model prediction is clinically validated. The paper's reported metrics are not results from this repository. Train and evaluate on properly licensed data with a held-out, preferably external, cohort. Do not use outputs for diagnosis, treatment or growth decisions. Protect patient privacy and follow dataset licensing, ethics and consent requirements.
