from __future__ import annotations
from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class HandXrayDataset(Dataset):
    """CSV columns: image, bone_age. Image paths are relative to image_dir."""
    def __init__(self, csv_file: str, image_dir: str, image_size: int = 224, augment: bool = False):
        self.frame = pd.read_csv(csv_file)
        required = {"image", "bone_age"}
        if not required.issubset(self.frame.columns):
            raise ValueError(f"CSV must contain columns: {sorted(required)}")
        self.image_dir = Path(image_dir)
        ops = [transforms.Resize((image_size, image_size))]
        if augment:
            ops += [transforms.RandomRotation(8), transforms.RandomAffine(degrees=0, scale=(0.95, 1.05))]
        ops += [transforms.ToTensor(), transforms.Normalize([0.485]*3, [0.229]*3)]
        self.transform = transforms.Compose(ops)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        path = self.image_dir / str(row["image"])
        image = Image.open(path).convert("RGB")
        return self.transform(image), float(row["bone_age"])
