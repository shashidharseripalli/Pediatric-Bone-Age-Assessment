import argparse, json
from pathlib import Path
import pandas as pd
from PIL import Image, UnidentifiedImageError
from .data import _column, resolve_image

def main():
    p=argparse.ArgumentParser(description="Audit RSNA-style CSV and image folder before training")
    p.add_argument("--csv",required=True); p.add_argument("--image-dir",required=True); p.add_argument("--output",default="artifacts/dataset_audit.json")
    a=p.parse_args(); df=pd.read_csv(a.csv)
    id_col=_column(df,("id","image","case id","case_id")); age_col=_column(df,("boneage","bone_age","bone age"))
    sex_col=_column(df,("male","sex","gender"),False)
    ids=df[id_col].astype(str); dup=ids[ids.duplicated()].unique().tolist()
    missing=[]; corrupt=[]
    for value in df[id_col]:
        try:
            path=resolve_image(a.image_dir,value)
            try:
                with Image.open(path) as im: im.verify()
            except (OSError,UnidentifiedImageError): corrupt.append(str(path))
        except FileNotFoundError: missing.append(str(value))
    report={"csv_rows":len(df),"unique_ids":int(ids.nunique()),"duplicate_ids":dup[:100],
      "missing_images_count":len(missing),"missing_image_ids_sample":missing[:100],
      "corrupt_images_count":len(corrupt),"corrupt_image_paths_sample":corrupt[:100],
      "bone_age_min_raw":float(pd.to_numeric(df[age_col]).min()),
      "bone_age_max_raw":float(pd.to_numeric(df[age_col]).max()),
      "sex_column_present":sex_col is not None,
      "ready_for_training":not dup and not missing and not corrupt and sex_col is not None}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
