# Pediatric Bone Age Assessment & Growth Trajectory Monitor

A research prototype inspired by:

**Pei et al. (2025), “Automated Bone Age Assessment and Adult Height Prediction from Pediatric Hand Radiographs via a Cascaded Deep Learning Framework.”** Journal of Medical Systems 49:170. https://doi.org/10.1007/s10916-025-02306-9

## What is included

- Streamlit interface for pediatric hand X-ray upload.
- Aspect-ratio-preserving preprocessing and basic sharpness/contrast checks.
- Trainable ResNet-18 whole-image bone-age regression baseline.
- Cascaded architecture scaffold: ResNet-50/101 FPN, YOLACT-inspired prototype-mask outputs, ROI extraction, and independent ResNet-18 grade heads for radius, ulna and hand-bone regions.
- Local longitudinal visit history using SQLite (stores anonymous code, date, ages and height; does not store X-ray images).
- **Unique feature — Skeletal Maturity Trajectory Monitor:** compares bone-age progression with chronological-age progression across visits and flags unusually large changes for clinician review.

## Important architecture distinction

The paper's pipeline uses hand-image preprocessing, YOLACT instance segmentation, a ResNet-101 feature backbone, parallel ResNet-18 classifiers for bone regions, China-05/RUS-CHN scoring, age-consistency correction and growth-chart-based adult-height prediction.

This repository is an evolving research prototype—not an exact reproduction. It includes a ResNet-18 whole-image regression baseline, longitudinal tracking, and an experimental cascaded architecture scaffold in `src/cascade_model.py`. The cascade provides a ResNet FPN, YOLACT-inspired prototype masks, ROI extraction, and three bone-region ResNet-18 grade heads. It is not yet trained end-to-end: target matching, complete detection/segmentation/grade training, validated China-05 scoring tables and adult-height growth-chart regression remain future work. The app will not fabricate predictions.

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Dataset format and training

Prepare an appropriately licensed dataset with images in one folder and a CSV containing:

| image | bone_age |
|---|---:|
| img_0001.png | 8.5 |
| img_0002.png | 9.2 |

Bone-age labels must be expert-annotated. Keep patient-level grouping when splitting data to prevent images from the same child leaking across training and validation sets.

```bash
python -m src.train --csv data/labels.csv --image-dir data/images --epochs 30 --output artifacts/bone_age_resnet18.pt
```

Then enter `artifacts/bone_age_resnet18.pt` in the app sidebar. The training script reports validation MAE and saves the best checkpoint. For a separate held-out test CSV, run:\n\n```bash\npython -m src.evaluate --csv data/test.csv --image-dir data/images --checkpoint artifacts/bone_age_resnet18.pt\n```\n\nThe evaluation script reports MAE, RMSE, Pearson correlation, and Bland–Altman bias/95% limits.

## Experimental cascaded architecture

See [`src/cascade_model.py`](src/cascade_model.py) and [`src/cascade_data_contract.md`](src/cascade_data_contract.md) for the model API, ROI format, required expert annotations and current limitations. The model forward pass can emit prototype masks, class logits, box offsets and mask coefficients; when ROI boxes and region IDs are supplied, it also emits separate grade logits for radius, ulna and hand-bone groups. Shape smoke tests are in `tests/test_cascade_shapes.py`.

This scaffold is not yet a trained detector/classifier and should not be described as a completed YOLACT reproduction. The research paper's exact segmentation and scoring behavior requires dataset-specific annotations, training losses, matching/post-processing and authorized China-05 references.

## Unique feature: longitudinal monitoring

Enter the same anonymous patient code for multiple visits. The app stores visit metadata locally in `data/trajectory_history.sqlite3` and calculates bone-age progression per chronological year, height change per year, change in the bone-age minus chronological-age relationship, and a simple review flag for unusually large progression differences.

This is a screening aid for data review, not a clinical rule or diagnosis. It does not establish growth velocity from a single visit.

## Evaluation and limitations

The paper reports bone-age MAE 0.25 years and adult-height MAE 1.75 cm for its own dataset/model. Those figures are **not** results from this repository. No trained weights or source clinical dataset are distributed here. Adult-height prediction is not currently implemented because validated population-specific growth references and model parameters are not supplied.

Before any research claim, evaluate on a held-out patient-level test set and report MAE, RMSE, Pearson correlation, Bland–Altman bias/limits of agreement, subgroup errors by age and sex, calibration, and external-site performance.

## Safety and privacy

Research/education only; not a medical device. Never use outputs to diagnose, treat, or make growth-related decisions. Obtain clinician oversight, appropriate ethics approval, dataset licenses and consent/de-identification safeguards. Do not upload identifiable patient data to a public repository.
