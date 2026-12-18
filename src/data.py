from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff")

def _column(frame, names, required=True):
    lookup = {str(c).strip().lower(): c for c in frame.columns}
    for name in names:
        if name in lookup:
            return lookup[name]
    if required:
        raise ValueError(f"Expected one of {names}; found {list(frame.columns)}")
    return None

def _male(value):
    if isinstance(value, bool):
        return float(value)
    text = str(value).strip().lower()
    if text in {"m", "male", "true", "1"}: return 1.0
    if text in {"f", "female", "false", "0"}: return 0.0
    raise ValueError(f"Unknown sex label: {value!r}")

def resolve_image(folder, value):
    folder, raw = Path(folder), str(value).strip()
    direct = folder / raw
    if direct.is_file(): return direct
    if Path(raw).suffix: raise FileNotFoundError(direct)
    for ext in EXTENSIONS:
        candidate = folder / (raw + ext)
        if candidate.is_file(): return candidate
    raise FileNotFoundError(f"No image for {raw!r} in {folder}; tried {EXTENSIONS}")

class HandXrayDataset(Dataset):
    """Supports RSNA id,boneage,male CSV; boneage is months by default."""
    def __init__(self, csv_file, image_dir, image_size=224, augment=False, age_unit="auto"):
        self.frame = pd.read_csv(csv_file).copy()
        self.image_dir = Path(image_dir)
        self.image_col = _column(self.frame, ("image", "id", "case id", "case_id"))
        self.age_col = _column(self.frame, ("boneage", "bone_age", "bone age"))
        self.sex_col = _column(self.frame, ("male", "sex", "gender"), required=False)
        if self.sex_col is None: raise ValueError("Training requires a male/sex/gender label.")
        if age_unit == "auto":
            age_unit = "months" if str(self.age_col).lower() == "boneage" else "years"
        if age_unit not in {"months", "years"}: raise ValueError("age_unit must be auto, months or years")
        self.frame["_age_years"] = pd.to_numeric(self.frame[self.age_col], errors="coerce") / (12 if age_unit == "months" else 1)
        if self.frame["_age_years"].isna().any() or (self.frame["_age_years"] <= 0).any() or (self.frame["_age_years"] > 25).any():
            raise ValueError("Invalid bone-age values after unit conversion; expected (0,25] years.")
        self.frame["_male"] = self.frame[self.sex_col].map(_male)
        self.frame["_path"] = self.frame[self.image_col].map(lambda x: resolve_image(self.image_dir, x))
        ops = [transforms.Resize((image_size, image_size))]
        if augment: ops += [transforms.RandomRotation(7), transforms.RandomAffine(degrees=0, scale=(0.97, 1.03))]
        ops += [transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]
        self.transform = transforms.Compose(ops)
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["_path"]) as im: image = im.convert("RGB")
        return self.transform(image), float(row["_age_years"]), float(row["_male"])
