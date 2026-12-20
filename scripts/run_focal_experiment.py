"""Run a real-data focal-loss CNN experiment with the saved patient split."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import list_records
from src.dataset import load_record_dataset
from src.evaluation import evaluate_predictions
from src.labels import AAMI_CLASSES
from src.models.cnn import ECG1DCNN
from src.split import patient_split
from src.training import train_model


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    data_dir = ROOT / cfg["dataset"]["data_dir"]
    records = list_records(data_dir)
    train_records, val_records, test_records = patient_split(records, seed=cfg["seed"])
    x_train, y_train, _ = load_record_dataset(data_dir, train_records)
    x_val, y_val, _ = load_record_dataset(data_dir, val_records)
    x_test, y_test, _ = load_record_dataset(data_dir, test_records)
    counts = np.bincount(y_train, minlength=len(AAMI_CLASSES))
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    tensor_data = lambda x, y: TensorDataset(torch.tensor(x, dtype=torch.float32),
                                             torch.tensor(y, dtype=torch.long))
    batch = cfg["training"]["batch_size"]
    train_loader = DataLoader(tensor_data(x_train, y_train), batch_size=batch, shuffle=True)
    val_loader = DataLoader(tensor_data(x_val, y_val), batch_size=batch)
    test_loader = DataLoader(tensor_data(x_test, y_test), batch_size=batch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ECG1DCNN(x_train.shape[1], len(AAMI_CLASSES))
    model, history = train_model(
        model, train_loader, val_loader, device, epochs=50,
        learning_rate=cfg["training"]["learning_rate"], class_weights=weights,
        checkpoint_path=ROOT / "models" / "cnn_focal.pt", patience=8,
        loss_type="focal", focal_gamma=2.0)
    predictions = []
    model.eval()
    with torch.no_grad():
        for x, _ in test_loader:
            predictions.extend(model(x.to(device)).argmax(1).cpu().numpy())
    metrics = evaluate_predictions(y_test, predictions, AAMI_CLASSES)
    out = ROOT / "outputs" / "metrics"
    (out / "cnn_focal_metrics.json").write_text(json.dumps({
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
        "classification_report": metrics["classification_report"],
        "specificity_one_vs_rest": metrics["specificity_one_vs_rest"],
        "epochs_requested": 50, "patience": 8, "loss": "focal(gamma=2)",
    }, indent=2))
    (out / "cnn_focal_history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps({"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}))


if __name__ == "__main__":
    main()
