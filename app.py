from datetime import date
from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from src.model import load_model, predict_with_uncertainty
from src.preprocessing import preprocess_hand
from src.trajectory import add_visit, get_visits, summarize_trajectory

st.set_page_config(page_title="Pediatric Bone Age Lab", page_icon="🦴", layout="wide")
st.title("Pediatric Bone Age Assessment")
st.caption("Research prototype only — not for clinical diagnosis or treatment decisions.")
checkpoint=st.sidebar.text_input("Model checkpoint","artifacts/bone_age_sex_resnet18.pt")
samples=st.sidebar.slider("MC-dropout passes",5,50,20,5)
tab1,tab2,tab3=st.tabs(["X-ray analysis","Growth trajectory","Dataset & model"])
with tab1:
    left,right=st.columns(2)
    with left:
        uploaded=st.file_uploader("Upload hand X-ray",type=["png","jpg","jpeg","webp","tif","tiff"])
        chronological_age=st.number_input("Chronological age (years)",.1,25.0,10.0,.1)
        height=st.number_input("Current height (cm)",30.0,230.0,140.0,.5)
        patient_code=st.text_input("Anonymous patient code (optional)")
        visit_date=st.date_input("Visit date",value=date.today())
        run=st.button("Analyze X-ray",type="primary",disabled=uploaded is None)
    if uploaded:
        source=Image.open(uploaded).convert("RGB")
        processed,quality=preprocess_hand(source)
        with right:
            st.image(source,caption="Uploaded radiograph",use_container_width=True)
            st.image(processed,caption="Aspect-ratio-preserved model input",use_container_width=True)
            st.subheader("Image quality diagnostics")
            q1,q2=st.columns(2); q1.metric("Sharpness",quality["laplacian_variance"]); q2.metric("Contrast",quality["contrast_std"])
            if quality["low_sharpness_warning"] or quality["low_contrast_warning"]:
                st.warning("Potential blur/low-contrast warning. This automated check cannot establish diagnostic image quality.")
    if run and uploaded:
        if not Path(checkpoint).is_file():
            st.error("No trained checkpoint found. Train the model first; no prediction will be fabricated.")
        else:
            try:
                model,device=load_model(checkpoint)
                tfm=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
                result=predict_with_uncertainty(model,tfm(processed).unsqueeze(0).to(device),samples)
                age=float(result["bone_age_mean"].item()); spread=float(result["bone_age_std"].item())
                male=float(result["male_probability"].item())
                a,b,c=st.columns(3)
                a.metric("Predicted bone age",f"{age:.2f} years",f"{age*12:.1f} months")
                b.metric("MC-dropout spread",f"{spread:.3f} years",f"{spread*12:.2f} months")
                c.metric("Male-label probability",f"{male*100:.1f}%")
                st.caption("MC-dropout spread is an experimental uncertainty proxy, not a calibrated confidence interval. Sex output predicts the dataset label; it is not a clinical determination.")
                st.metric("Bone age − chronological age",f"{age-chronological_age:+.2f} years")
                st.warning("Research-only output. A qualified clinician must interpret radiographs.")
                if patient_code.strip():
                    add_visit(patient_code.strip(),str(visit_date),chronological_age,age,height)
                    st.success("Visit metadata saved locally. The radiograph itself is not stored.")
            except Exception as exc: st.exception(exc)
with tab2:
    code=st.text_input("Anonymous patient code",key="history_code")
    if code:
        history=get_visits(code.strip())
        if history.empty: st.info("No saved visits for this code.")
        else:
            st.dataframe(history,use_container_width=True)
            summary=summarize_trajectory(history)
            st.subheader("Skeletal maturity trajectory monitor")
            if "bone_age_progression_per_year" in summary:
                a,b,c=st.columns(3)
                a.metric("Bone-age progression / year",summary["bone_age_progression_per_year"])
                b.metric("Height change / year",f'{summary["height_change_cm_per_year"]} cm')
                c.metric("Bone age − chronological age",f'{summary["bone_age_minus_chronological_age"]} years')
                st.warning(summary["message"]) if summary["review_flag"] else st.info(summary["message"])
            else: st.info(summary["message"])
with tab3:
    st.write("Training CSV: id,boneage,male. The loader treats boneage as months and converts it to years.")
    st.write("Image formats: PNG, JPG, JPEG, TIFF and WebP. The model uses a shared ResNet-18 encoder with age-regression and sex-label heads.")
    st.write("Unique additions: MC-dropout uncertainty proxy and longitudinal skeletal-maturity tracking.")
    st.write("The YOLACT-inspired cascade is still an untrained scaffold: it needs segmentation masks, boxes and expert grade labels.")
    st.write("The provided test CSV has no bone-age ground truth. It cannot support bone-age accuracy evaluation. Adult-height prediction is not implemented.")
    metrics=Path("artifacts/evaluation.json")
    if metrics.exists():
        import json
        st.subheader("Labeled hold-out evaluation"); st.json(json.loads(metrics.read_text()))
    else: st.info("No held-out evaluation report exists yet.")
