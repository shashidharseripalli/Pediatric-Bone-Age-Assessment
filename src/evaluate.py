from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import HandXrayDataset
from .model import load_model

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",required=True); p.add_argument("--image-dir",required=True)
    p.add_argument("--checkpoint",required=True); p.add_argument("--output",default="artifacts/evaluation.json")
    a=p.parse_args()
    ds=HandXrayDataset(a.csv,a.image_dir,augment=False)
    loader=DataLoader(ds,batch_size=32,shuffle=False)
    model,device=load_model(a.checkpoint)
    actual=[]; predicted=[]
    with torch.no_grad():
        for x,y in loader:
            predicted.extend(model(x.to(device)).cpu().numpy().tolist())
            actual.extend(y.numpy().tolist())
    y=np.asarray(actual,dtype=float); p=np.asarray(predicted,dtype=float)
    err=p-y; mae=float(np.mean(np.abs(err))); rmse=float(np.sqrt(np.mean(err**2)))
    pearson=float(np.corrcoef(y,p)[0,1]) if len(y)>1 and np.std(y)>0 and np.std(p)>0 else None
    bias=float(np.mean(err)); sd=float(np.std(err,ddof=1)) if len(err)>1 else 0.0
    result={"n":int(len(y)),"mae_years":mae,"rmse_years":rmse,"pearson_r":pearson,
            "bland_altman_bias_years":bias,
            "bland_altman_lower_95_years":bias-1.96*sd,
            "bland_altman_upper_95_years":bias+1.96*sd}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=="__main__": main()
