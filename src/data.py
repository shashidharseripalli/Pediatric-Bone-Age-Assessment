from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

EXTENSIONS=(".png",".jpg",".jpeg",".webp",".tif",".tiff")

def _column(frame,names,required=True):
    lookup={str(c).strip().lower():c for c in frame.columns}
    for name in names:
        if name in lookup:return lookup[name]
    if required:raise ValueError(f"Expected one of {names}; found {list(frame.columns)}")
    return None

def _male(value):
    if isinstance(value,bool):return float(value)
    text=str(value).strip().lower()
    if text in {"m","male","true","1"}:return 1.0
    if text in {"f","female","false","0"}:return 0.0
    raise ValueError(f"Unknown sex label: {value!r}")

def resolve_image(folder,value):
    folder,raw=Path(folder),str(value).strip()
    direct=folder/raw
    if direct.is_file():return direct
    if Path(raw).suffix:raise FileNotFoundError(direct)
    for ext in EXTENSIONS:
        path=folder/(raw+ext)
        if path.is_file():return path
    raise FileNotFoundError(f"No image for {raw!r} in {folder}; tried {EXTENSIONS}")

def prepare_hand_image(image,image_size=224):
    """Grayscale conversion + aspect-ratio-preserving black padding, shared by train/inference."""
    image=image.convert("L").convert("RGB")
    contained=ImageOps.contain(image,(image_size,image_size),method=Image.Resampling.BILINEAR)
    canvas=Image.new("RGB",(image_size,image_size),(0,0,0))
    canvas.paste(contained,((image_size-contained.width)//2,(image_size-contained.height)//2))
    return canvas

class HandXrayDataset(Dataset):
    """RSNA-style loader; 'boneage' labels are months and are converted to years."""
    def __init__(self,csv_file,image_dir,image_size=224,augment=False,age_unit="auto"):
        self.frame=pd.read_csv(csv_file).copy()
        self.image_col=_column(self.frame,("image","id","case id","case_id"))
        self.age_col=_column(self.frame,("boneage","bone_age","bone age"))
        self.sex_col=_column(self.frame,("male","sex","gender"),False)
        if self.sex_col is None:raise ValueError("Training requires a male/sex/gender label.")
        if age_unit=="auto":age_unit="months" if str(self.age_col).strip().lower()=="boneage" else "years"
        if age_unit not in {"months","years"}:raise ValueError("age_unit must be auto, months or years.")
        ages=pd.to_numeric(self.frame[self.age_col],errors="coerce")
        self.frame["_age_years"]=ages/(12 if age_unit=="months" else 1)
        if self.frame["_age_years"].isna().any() or ((self.frame["_age_years"]<=0)|(self.frame["_age_years"]>25)).any():
            raise ValueError("Invalid bone-age values after conversion; expected (0,25] years.")
        self.frame["_male"]=self.frame[self.sex_col].map(_male)
        self.frame["_path"]=self.frame[self.image_col].map(lambda x:resolve_image(image_dir,x))
        self.image_size=image_size
        ops=[]
        if augment:ops += [transforms.RandomRotation(7),transforms.RandomAffine(degrees=0,scale=(.97,1.03))]
        ops += [transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform=transforms.Compose(ops)
    def __len__(self):return len(self.frame)
    def __getitem__(self,index):
        row=self.frame.iloc[index]
        with Image.open(row["_path"]) as source:image=prepare_hand_image(source,self.image_size)
        return self.transform(image),float(row["_age_years"]),float(row["_male"])
