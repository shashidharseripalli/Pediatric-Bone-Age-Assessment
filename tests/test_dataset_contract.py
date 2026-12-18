import pandas as pd
import pytest
import torch
from PIL import Image
from src.data import HandXrayDataset
from src.model import BoneAgeSexNet, predict_with_uncertainty

def test_rsna_months_and_webp(tmp_path):
    images=tmp_path/"images"; images.mkdir()
    Image.new("RGB",(96,128),(120,120,120)).save(images/"1377.webp")
    labels=tmp_path/"labels.csv"
    pd.DataFrame({"id":[1377],"boneage":[180],"male":[False]}).to_csv(labels,index=False)
    ds=HandXrayDataset(str(labels),str(images))
    x,age,sex=ds[0]
    assert tuple(x.shape)==(3,224,224)
    assert age==pytest.approx(15.0)
    assert sex==0.0

def test_multitask_forward_and_mc_dropout():
    model=BoneAgeSexNet().eval()
    x=torch.randn(1,3,224,224)
    out=model(x)
    assert out["bone_age_years"].shape==(1,)
    assert out["male_logit"].shape==(1,)
    pred=predict_with_uncertainty(model,x,samples=3)
    assert pred["bone_age_mean"].shape==(1,)
    assert pred["bone_age_std"].shape==(1,)
    assert pred["male_probability"].shape==(1,)
