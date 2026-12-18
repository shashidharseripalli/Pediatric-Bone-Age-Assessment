import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from .data import HandXrayDataset
from .model import load_model

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",required=True); p.add_argument("--image-dir",required=True)
    p.add_argument("--checkpoint",required=True); p.add_argument("--output",default="artifacts/evaluation.json")
    p.add_argument("--age-unit",choices=["auto","months","years"],default="auto"); a=p.parse_args()
    ds=HandXrayDataset(a.csv,a.image_dir,augment=False,age_unit=a.age_unit)
    model,device=load_model(a.checkpoint); actual=[]; predicted=[]; sex=[]; sex_pred=[]
    with torch.no_grad():
        for x,y,s in DataLoader(ds,batch_size=32,shuffle=False):
            out=model(x.to(device)); actual.extend(y.tolist()); predicted.extend(out["bone_age_years"].cpu().tolist())
            sex.extend(s.int().tolist()); sex_pred.extend((out["male_logit"].sigmoid().cpu()>=.5).int().tolist())
    y,pred=np.asarray(actual),np.asarray(predicted); err=pred-y; bias=float(err.mean())
    sd=float(err.std(ddof=1)) if len(err)>1 else 0.0
    result={"n":len(y),"bone_age_mae_years":float(np.abs(err).mean()),
      "bone_age_mae_months":float(np.abs(err).mean()*12),"bone_age_rmse_years":float(np.sqrt(np.mean(err**2))),
      "pearson_r":float(np.corrcoef(y,pred)[0,1]) if y.std() and pred.std() else None,
      "bland_altman_bias_years":bias,"bland_altman_lower_95_years":bias-1.96*sd,
      "bland_altman_upper_95_years":bias+1.96*sd,
      "sex_accuracy":float(accuracy_score(sex,sex_pred)),"sex_f1_male":float(f1_score(sex,sex_pred,zero_division=0))}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
