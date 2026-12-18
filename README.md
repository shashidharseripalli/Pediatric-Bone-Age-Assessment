# Pediatric Bone Age Assessment

Research prototype based on the supplied `BoneAge_Pipeline.ipynb`. The notebook's `%%writefile` source modules have been extracted into a conventional Python project, syntax-checked, and smoke-tested.

## Run locally
Use Python 3.10–3.12 (the supplied notebook documents 3.9–3.12; newer Python versions may have binary-wheel compatibility issues).

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app/demo.py --ckpt runs_quick/baseline/best.pt --sex-ckpt runs_quick/sex_group/best.pt --eval-dir runs_quick/baseline/eval
```

The UI starts at `http://127.0.0.1:7860`.

## Required data and training
The RSNA Pediatric Bone Age dataset is not included. Configure Kaggle credentials securely (do not paste tokens into notebooks or commit them), download the dataset using `python scripts/download_data.py`, then run the notebook's training/evaluation workflow or the module scripts using the YAML configs. The UI requires trained checkpoint files:
- `runs_quick/baseline/best.pt` (age regression)
- `runs_quick/sex_group/best.pt` (sex/age-group classifier; optional, if absent sex must be selected manually)
- `runs_quick/baseline/eval/metrics.json` (held-out test evaluation, optional)

No pretrained project checkpoints or RSNA images are bundled. Consequently, this deliverable does not claim real patient predictions or measured model performance yet. Evaluation tab displays the actual `metrics.json` only when it exists.

## Checks performed on this extracted source
- Python syntax compilation for all project `.py` files.
- Core imports (preprocessing, dataset, both model definitions, inference and UI).
- Synthetic preprocessing test.
- Forward pass through age regressor and sex/age-group classifier.
- Gradio Blocks app construction.

## Important
Research prototype only, not a medical device. Do not use for diagnosis or treatment decisions. Dataset performance must be measured on held-out data and externally validated before any clinical interpretation.
