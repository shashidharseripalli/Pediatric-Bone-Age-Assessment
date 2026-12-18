import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from .data import HandXrayDataset
from .model import BoneAgeSexNet

def main():
    p=argparse.ArgumentParser(description="Train RSNA bone-age and sex multi-task model")
    p.add_argument("--csv",required=True); p.add_argument("--image-dir",required=True)
    p.add_argument("--output",default="artifacts/bone_age_sex_resnet18.pt")
    p.add_argument("--epochs",type=int,default=25); p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--age-unit",choices=["auto","months","years"],default="auto")
    p.add_argument("--workers",type=int,default=0); a=p.parse_args()
    torch.manual_seed(42)
    base=HandXrayDataset(a.csv,a.image_dir,augment=False,age_unit=a.age_unit)
    idx=np.arange(len(base)); sex=base.frame["_male"].astype(int).to_numpy()
    tr,va=train_test_split(idx,test_size=.2,random_state=42,stratify=sex)
    aug=HandXrayDataset(a.csv,a.image_dir,augment=True,age_unit=a.age_unit)
    train_loader=DataLoader(Subset(aug,tr),batch_size=a.batch_size,shuffle=True,num_workers=a.workers)
    val_loader=DataLoader(Subset(base,va),batch_size=a.batch_size,shuffle=False,num_workers=a.workers)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=BoneAgeSexNet().to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    age_loss=nn.SmoothL1Loss(); sex_loss=nn.BCEWithLogitsLoss()
    best=float("inf"); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,a.epochs+1):
        model.train(); total=0
        for x,y,s in train_loader:
            x,y,s=x.to(device),y.to(device),s.to(device); opt.zero_grad(set_to_none=True)
            pred=model(x); loss=age_loss(pred["bone_age_years"],y)+.25*sex_loss(pred["male_logit"],s)
            loss.backward(); opt.step(); total+=loss.item()*len(y)
        model.eval(); errs=[]; correct=0; count=0
        with torch.no_grad():
            for x,y,s in val_loader:
                pred=model(x.to(device)); errs.extend((pred["bone_age_years"].cpu()-y).abs().tolist())
                correct+=int(((pred["male_logit"].sigmoid().cpu()>=.5)==s.bool()).sum()); count+=len(s)
        mae=float(np.mean(errs)); acc=correct/max(1,count)
        print(f"Epoch {epoch}/{a.epochs}: loss={total/len(tr):.4f}, val_MAE={mae:.4f} years ({mae*12:.2f} months), sex_accuracy={acc:.3f}")
        if mae<best:
            best=mae
            torch.save({"model_state_dict":model.state_dict(),"val_mae_years":best,"val_sex_accuracy":acc,
                        "epoch":epoch,"architecture":"BoneAgeSexNet-ResNet18","age_unit":"years"},out)
    summary={"best_val_mae_years":best,"best_val_mae_months":best*12,"device":device,
             "train_images":len(tr),"validation_images":len(va),
             "split_note":"Image-level random split; patient IDs are not present in the supplied CSV."}
    (out.parent/"training_summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
