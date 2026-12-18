# Dataset files — local only

This repository intentionally does not contain the pediatric radiographs or patient-linked labels.

## Expected local layout

```text
data/
  images/                         # extracted training images (WebP)
  test-images/                    # extracted test images (PNG)
  boneage-training-dataset.csv    # id,boneage,male; boneage is months
  boneage-test-dataset.csv        # Case ID,Sex; no bone-age ground truth
```

The training archive is approximately 9.12 GB and contains 12,611 pediatric hand radiographs. The supplied test set contains 200 PNG images. These files are intentionally excluded from Git by the root .gitignore.

## Why data is not committed

Pediatric radiographs and associated age/sex labels are sensitive medical research data. The dataset's redistribution license and authorization for republication in this public repository have not been verified. Do not push the images, labels, DICOM metadata, or patient records to public GitHub unless the dataset terms explicitly permit redistribution and all privacy/ethics requirements are satisfied.

Obtain the dataset through its authorized source, retain its license/terms, and store it locally. Do not remove the ignore rules just to force-upload it.

## Training

After extracting the authorized training archive into `data/images/` and placing the CSV at `data/boneage-training-dataset.csv`:

```bash
python -m src.validate_dataset --csv data/boneage-training-dataset.csv --image-dir data/images
python -m src.train --csv data/boneage-training-dataset.csv --image-dir data/images --epochs 25 --batch-size 16
```

The test CSV has no bone-age ground truth. Use it for batch inference, not bone-age accuracy evaluation.
