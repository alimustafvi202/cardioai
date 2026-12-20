"""Generate actual-result figures and a model-comparison table."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import list_records
from src.dataset import load_record_dataset
from src.labels import AAMI_CLASSES
from src.split import patient_split
from src.models.cnn import ECG1DCNN
from src.explainability import grad_cam_1d, integrated_gradients


def confusion_plot(matrix, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix)
    ax.set_xticks(range(len(AAMI_CLASSES)), AAMI_CLASSES)
    ax.set_yticks(range(len(AAMI_CLASSES)), AAMI_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            ax.text(j, i, matrix[i][j], ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    metrics_dir = ROOT / "outputs" / "metrics"
    figures_dir = ROOT / "outputs" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    cnn = json.loads((metrics_dir / "cnn_metrics.json").read_text())
    lstm = json.loads((metrics_dir / "lstm_metrics.json").read_text())

    confusion_plot(cnn["confusion_matrix"], "CNN Confusion Matrix",
                   figures_dir / "cnn_confusion_matrix.png")
    confusion_plot(lstm["confusion_matrix"], "LSTM Confusion Matrix",
                   figures_dir / "lstm_confusion_matrix.png")

    comparison = pd.DataFrame([
        {"model": "1D-CNN", "accuracy": cnn["accuracy"], "macro_f1": cnn["macro_f1"]},
        {"model": "LSTM", "accuracy": lstm["accuracy"], "macro_f1": lstm["macro_f1"]},
    ])
    comparison.to_csv(metrics_dir / "model_comparison.csv", index=False)

    focal_path = metrics_dir / "cnn_focal_metrics.json"
    if focal_path.exists():
        focal = json.loads(focal_path.read_text())
        loss_comparison = pd.DataFrame([
            {"experiment": "weighted CE", "accuracy": cnn["accuracy"], "macro_f1": cnn["macro_f1"]},
            {"experiment": "focal gamma=2", "accuracy": focal["accuracy"], "macro_f1": focal["macro_f1"]},
        ])
        loss_comparison.to_csv(metrics_dir / "loss_comparison.csv", index=False)
        fig, ax = plt.subplots()
        ax.bar(loss_comparison["experiment"], loss_comparison["macro_f1"])
        ax.set_ylabel("Macro-F1")
        ax.set_title("Weighted CE versus focal loss")
        fig.tight_layout()
        fig.savefig(figures_dir / "loss_comparison.png", dpi=160)
        plt.close(fig)

    ablation_path = metrics_dir / "ablation_results.json"
    if ablation_path.exists():
        ablation = pd.DataFrame(json.loads(ablation_path.read_text()))
        ablation.to_csv(metrics_dir / "ablation_results.csv", index=False)
        fig, ax = plt.subplots()
        ax.bar(ablation["variant"], ablation["macro_f1"])
        ax.set_ylabel("Macro-F1")
        ax.set_title("Controlled CNN ablation study")
        fig.tight_layout()
        fig.savefig(figures_dir / "ablation_results.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots()
    x = range(len(comparison))
    ax.bar([i - .17 for i in x], comparison["accuracy"], width=.34, label="Accuracy")
    ax.bar([i + .17 for i in x], comparison["macro_f1"], width=.34, label="Macro-F1")
    ax.set_xticks(list(x), comparison["model"])
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Patient-independent model comparison")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    cnn_history = json.loads((metrics_dir / "training_history.json").read_text())
    fig, ax = plt.subplots()
    ax.plot(cnn_history["train_loss"], label="Train")
    ax.plot(cnn_history["val_loss"], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("CNN training and validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "cnn_training_history.png", dpi=160)
    plt.close(fig)

    checkpoint = ROOT / "models" / "cnn_best.pt"
    data_dir = ROOT / "data" / "mitdb"
    if checkpoint.exists():
        records = list_records(data_dir)
        _, _, test_records = patient_split(records, seed=42)
        x, y, _ = load_record_dataset(data_dir, test_records)
        if len(x):
            model = ECG1DCNN(input_length=x.shape[1], num_classes=len(AAMI_CLASSES))
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model_state"])
            sample = torch.tensor(x[0], dtype=torch.float32)
            cam, logits = grad_cam_1d(model, sample)
            pred = int(logits.argmax())
            ig = integrated_gradients(model, sample, pred)
            fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
            axes[0].plot(sample.numpy())
            axes[0].set_title("ECG waveform")
            axes[1].plot(cam)
            axes[1].set_title("1D Grad-CAM")
            axes[2].plot(ig)
            axes[2].set_title("Integrated Gradients (zero baseline)")
            fig.tight_layout()
            fig.savefig(figures_dir / "explainability_example.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    main()
