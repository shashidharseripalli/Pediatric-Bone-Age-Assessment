from __future__ import annotations
from datetime import date
from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from src.model import load_model
from src.preprocessing import preprocess_hand
from src.trajectory import add_visit, get_visits, summarize_trajectory

st.set_page_config(page_title="Pediatric Bone Age Lab", page_icon="🦴", layout="wide")
st.title("Pediatric Bone Age Assessment")
st.caption("Research prototype inspired by Pei et al. (Journal of Medical Systems, 2025). Not for clinical diagnosis.")
ckpt = st.sidebar.text_input("Model checkpoint", "artifacts/bone_age_resnet18.pt")
tab1, tab2, tab3 = st.tabs(["X-ray analysis", "Growth trajectory", "Model status"])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        uploaded = st.file_uploader("Upload a pediatric hand X-ray", type=["png","jpg","jpeg","tif","tiff"])
        chronological_age = st.number_input("Chronological age (years)", 3.0, 18.0, 10.0, 0.1)
        sex = st.selectbox("Sex (for clinical context only)", ["Female", "Male", "Not specified"])
        height = st.number_input("Current height (cm)", 50.0, 220.0, 140.0, 0.5)
        patient_code = st.text_input("Anonymous patient code (optional)")
        visit_date = st.date_input("Visit date", value=date.today())
        run = st.button("Analyze X-ray", type="primary", disabled=uploaded is None)
    if uploaded:
        image = Image.open(uploaded)
        processed, quality = preprocess_hand(image)
        with right:
            st.image(image, caption="Uploaded radiograph", use_container_width=True)
            st.image(processed, caption="Normalized model input", use_container_width=True)
            st.write("Image quality checks", quality)
            if quality["low_sharpness_warning"] or quality["low_contrast_warning"]:
                st.warning("Image quality may be inadequate. Consider obtaining a properly acquired radiograph.")
    if run and uploaded:
        if not Path(ckpt).exists():
            st.error("No trained checkpoint found. Train the model using your labeled dataset first. The app will not invent a prediction.")
        else:
            try:
                model, device = load_model(ckpt)
                tfm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
                    transforms.Normalize([0.485]*3,[0.229]*3)])
                x = tfm(processed).unsqueeze(0).to(device)
                with torch.no_grad():
                    bone_age = float(model(x).item())
                st.metric("Predicted bone age", f"{bone_age:.2f} years")
                st.metric("Bone age difference", f"{bone_age-chronological_age:+.2f} years")
                st.info("This is a baseline whole-image ResNet-18 estimate, not the paper's validated YOLACT + parallel-ResNet China-05 system. Do not use for medical decisions.")
                if patient_code.strip():
                    add_visit(patient_code.strip(), str(visit_date), chronological_age, bone_age, height)
                    st.success("Visit saved locally to the trajectory database (image not stored).")
            except Exception as exc:
                st.exception(exc)

with tab2:
    code = st.text_input("Anonymous patient code to retrieve", key="history_code")
    if code:
        history = get_visits(code.strip())
        if history.empty:
            st.info("No saved visits for this code.")
        else:
            st.dataframe(history, use_container_width=True)
            summary = summarize_trajectory(history)
            st.subheader("Longitudinal maturity monitor")
            if "bone_age_progression_per_year" in summary:
                a,b,c = st.columns(3)
                a.metric("Bone-age progression / year", summary["bone_age_progression_per_year"])
                b.metric("Height change / year (cm)", summary["height_change_cm_per_year"])
                c.metric("BA − chronological age", summary["bone_age_minus_chronological_age"])
                if summary["review_flag"]: st.warning(summary["message"])
                else: st.info(summary["message"])
            else: st.info(summary["message"])

with tab3:
    st.write("Architecture currently implemented: ResNet-18 whole-hand regression baseline, preprocessing, and longitudinal visit tracking.")
    st.write("Not yet implemented: YOLACT instance segmentation, bone-specific ROI classifiers, China-05 grade-to-score tables, and validated adult-height growth-chart regression.")
    st.write("A trained checkpoint and an appropriately licensed, expert-labeled dataset are required for inference.")
    metrics_path = Path("artifacts/evaluation.json")
    if metrics_path.exists():
        import json
        metrics = json.loads(metrics_path.read_text())
        st.subheader("Held-out evaluation from this repository")
        st.json(metrics)
    else:
        st.info("No evaluation report found. Run: python -m src.evaluate --csv data/test.csv --image-dir data/images --checkpoint artifacts/bone_age_resnet18.pt")
    st.caption("The paper's reported MAE values are literature results, not results of this repository.")
