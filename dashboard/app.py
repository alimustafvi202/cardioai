"""CardioExplain AI research demonstration dashboard."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
import json
import numpy as np
import torch

from src.labels import AAMI_CLASSES
from src.models.cnn import ECG1DCNN

st.set_page_config(page_title="CardioExplain AI", layout="wide")
st.title("CardioExplain AI")
st.caption("Explainable Deep Learning for Patient-Independent ECG Arrhythmia Classification")

pages = [
    "Research Overview", "Dataset Explorer", "ECG Classification",
    "Explainable AI", "Model Performance", "Research Experiments", "About Research",
]
page = st.sidebar.radio("Navigation", pages)

if page == "Research Overview":
    st.header("Research Overview")
    st.write(
        "Software-only research framework for five-class AAMI heartbeat classification "
        "using MIT-BIH and patient-independent record-level validation."
    )
    st.subheader("Models")
    st.write("Primary 1D-CNN; comparative ECG-LSTM.")
    st.subheader("AAMI classes")
    st.write("N (normal), S (supraventricular), V (ventricular), F (fusion), Q (unknown/paced)")

elif page == "Dataset Explorer":
    st.header("Dataset Explorer")
    metrics = ROOT / "outputs" / "metrics" / "aami_class_totals.csv"
    if metrics.exists():
        st.dataframe(pd.read_csv(metrics), use_container_width=True)
        st.bar_chart(pd.read_csv(metrics).set_index("class")["count"])
    else:
        st.info("Run scripts/phase1_inventory.py to generate dataset metrics.")

elif page == "ECG Classification":
    st.header("ECG Classification")
    st.warning("Demonstration only; not a clinical diagnostic application.")
    uploaded = st.file_uploader("Upload .npy or fixed-length .csv heartbeat", type=["npy", "csv"])
    model_path = ROOT / "models" / "cnn_best.pt"
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".npy"):
                signal = np.load(uploaded, allow_pickle=False)
            else:
                frame = pd.read_csv(uploaded)
                signal = frame.iloc[:, 0].to_numpy() if frame.shape[1] == 1 else frame.to_numpy().squeeze()

            signal = np.asarray(signal, dtype=np.float32).squeeze()
            if signal.ndim != 1:
                raise ValueError("Expected a single one-dimensional heartbeat.")
            if signal.size < 216:
                raise ValueError(
                    f"Uploaded signal has {signal.size} samples; at least 216 are required."
                )
            if not np.isfinite(signal).all():
                raise ValueError("Uploaded signal contains NaN or infinite values.")

            if signal.size != 216:
                source_positions = np.linspace(0.0, 1.0, signal.size)
                target_positions = np.linspace(0.0, 1.0, 216)
                model_signal = np.interp(
                    target_positions, source_positions, signal
                ).astype(np.float32)
                st.warning(
                    f"{signal.size} samples were resampled to the model input length "
                    "of 216 using linear interpolation."
                )
            else:
                model_signal = signal

            if not model_path.exists():
                st.error("No trained CNN checkpoint is present.")
            else:
                checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
                state = checkpoint["model_state"] if isinstance(checkpoint, dict) and "model_state" in checkpoint else checkpoint
                model = ECG1DCNN(input_length=216, num_classes=len(AAMI_CLASSES))
                model.load_state_dict(state)
                model.eval()

                std = float(np.std(model_signal))
                normalized = (
                    (model_signal - np.mean(model_signal)) / std
                    if std > np.finfo(np.float32).eps
                    else np.zeros_like(model_signal)
                )
                input_tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    probabilities = torch.softmax(model(input_tensor), dim=1).squeeze(0)

                prediction = int(probabilities.argmax().item())
                st.success(f"Predicted AAMI class: **{AAMI_CLASSES[prediction]}**")
                st.dataframe(
                    pd.DataFrame({
                        "AAMI class": AAMI_CLASSES,
                        "probability": probabilities.numpy(),
                    }).sort_values("probability", ascending=False).reset_index(drop=True)
                )
                st.line_chart(pd.DataFrame({"ECG": normalized}))
        except Exception as exc:
            st.error(f"Unable to process upload: {exc}")

elif page == "Explainable AI":
    st.header("Explainable AI")
    st.write(
        "The implementation provides 1D Grad-CAM and Integrated Gradients. "
        "Attributions are not evidence of physiological causality."
    )

elif page == "Model Performance":
    st.header("Model Performance")
    cnn_path = ROOT / "outputs" / "metrics" / "cnn_metrics.json"
    lstm_path = ROOT / "outputs" / "metrics" / "lstm_metrics.json"
    if cnn_path.exists() and lstm_path.exists():
        cnn = json.loads(cnn_path.read_text())
        lstm = json.loads(lstm_path.read_text())
        st.subheader("Actual executed-test results")
        st.dataframe(pd.DataFrame([
            {"model": "1D-CNN", "accuracy": cnn["accuracy"], "macro_f1": cnn["macro_f1"]},
            {"model": "LSTM", "accuracy": lstm["accuracy"], "macro_f1": lstm["macro_f1"]},
        ]))
        figure = ROOT / "outputs" / "figures" / "model_comparison.png"
        if figure.exists():
            st.image(str(figure), caption="Actual 1D-CNN versus LSTM test comparison")
        st.subheader("1D-CNN specificity (one-vs-rest)")
        st.dataframe(pd.DataFrame([cnn["specificity_one_vs_rest"]]))
    else:
        st.info("Run scripts/run_experiment.py and scripts/run_lstm_experiment.py to populate actual results.")

elif page == "Research Experiments":
    st.header("Research Experiments")
    metrics_dir = ROOT / "outputs" / "metrics"
    focal_path = metrics_dir / "cnn_focal_metrics.json"
    ablation_path = metrics_dir / "ablation_results.json"
    uncertainty_path = metrics_dir / "uncertainty_bootstrap.json"
    if focal_path.exists():
        focal = json.loads(focal_path.read_text())
        st.subheader("Focal-loss run")
        st.write(f"Accuracy {focal['accuracy']:.4f}; macro-F1 {focal['macro_f1']:.4f}")
    if ablation_path.exists():
        st.subheader("Controlled ablations")
        st.dataframe(pd.DataFrame(json.loads(ablation_path.read_text())))
    if uncertainty_path.exists():
        st.subheader("Bootstrap uncertainty")
        uncertainty = json.loads(uncertainty_path.read_text())
        st.json(uncertainty)
        st.caption(uncertainty["warning"])

else:
    st.header("About Research")
    st.write("Dataset: MIT-BIH Arrhythmia Database (PhysioNet).")
    st.write("This project does not contain or require hardware components.")
    st.write("No clinical deployment claims are made.")
