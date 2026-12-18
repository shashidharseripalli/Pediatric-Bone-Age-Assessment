# Cascaded model data contract

The optional cascaded model lives in `src/cascade_model.py`.

## Model stages

1. ResNet-50/101 feature extractor and feature-pyramid fusion.
2. YOLACT-inspired prototype-mask branch plus per-grid class, box-offset and mask-coefficient heads.
3. ROI extraction using supplied/detected boxes.
4. Three independent ResNet-18 grade classifiers: radius, ulna, and metacarpal/phalangeal group.

The implementation is deliberately labelled **YOLACT-inspired**, not an exact YOLACT reproduction. A full training pipeline still needs instance masks, boxes, bone-region labels, per-ROI expert grade labels, matched detection targets, and a validated post-processing/scoring implementation.

## Forward contract

```python
from src.cascade_model import CascadedBoneAgeNet
import torch

model = CascadedBoneAgeNet(num_grades=8, backbone="resnet50")
images = torch.randn(2, 3, 512, 512)
# Optional ROI rows: [batch_index, x1, y1, x2, y2] in input pixel coordinates.
rois = torch.tensor([[0, 20, 30, 110, 200]], dtype=torch.float32)
regions = torch.tensor([0])  # radius=0, ulna=1, hand_bones=2
outputs = model(images, rois, regions)
```

Without ROIs, outputs contain segmentation prototypes, class logits, box offsets and mask coefficients. With ROIs, the three grade heads also return one logits vector per ROI in `grade_logits`.

## Required annotations

For each image, collect:
- instance masks and bounding boxes for the anatomical regions;
- region class (radius, ulna, or hand bones);
- expert-assigned maturity grade for each annotated ROI;
- patient-level identifier for leakage-safe train/validation/test splitting;
- chronological age, sex, and expert bone-age reference for downstream analysis.

Do not infer or fabricate missing grade labels. China-05/RUS-CHN scoring tables must be obtained from an appropriate authorized source and independently checked before implementing a clinical scoring map.
