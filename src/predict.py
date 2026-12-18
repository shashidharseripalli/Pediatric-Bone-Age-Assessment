import argparse
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms
from .data import _column, resolve_image
from .model import load_model, predict_with_uncertainty

def main():
    p=argparse.ArgumentParser(description="Predict bone age for a test CSV without bone-age ground truth")
    p.add_argument("--csv",required=True); p.add_argument("--image-dir",required=True); p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",default="artifacts/test_predictions.csv"); p.add_argument("--mc-samples",type=int,default=20); a=p.parse_args()
    frame=pd.read_csv(a.csv); id_col=_column(frame,("case id","case_id","id","image")); sex_col=_column(frame,("sex","male","gender"),False)
    model,device=load_model(a.checkpoint)
    tfm=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
      transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    rows=[]
    for _,row in frame.iterrows():
        path=resolve_image(a.image_dir,row[id_col])
        with Image.open(path) as im: x=tfm(im.convert("RGB")).unsqueeze(0).to(device)
        result=predict_with_uncertainty(model,x,a.mc_samples); prob=float(result["male_probability"].item())
        rows.append({"id":row[id_col],"predicted_bone_age_years":float(result["bone_age_mean"].item()),
          "predicted_bone_age_months":float(result["bone_age_mean"].item()*12),
          "mc_dropout_std_years":float(result["bone_age_std"].item()),"male_probability":prob,
          "predicted_sex_label":"M" if prob>=.5 else "F",
          "provided_sex_label":row[sex_col] if sex_col else None})
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False)
    print(f"Saved {len(rows)} rows to {out}")
if __name__=="__main__": main()
