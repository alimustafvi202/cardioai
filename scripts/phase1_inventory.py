"""Phase 1: download MIT-BIH, inspect every record, and save provenance.

Run from the project root:
    python scripts/phase1_inventory.py
"""
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import download_mitdb, inspect_record, list_records  # noqa: E402
from src.labels import AAMI_CLASSES  # noqa: E402


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    np.random.seed(cfg["seed"])

    data_dir = ROOT / cfg["dataset"]["data_dir"]
    metrics_dir = ROOT / cfg["paths"]["outputs"] / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if len(list(data_dir.glob("*.hea"))) < 48:
        print("Downloading MIT-BIH Arrhythmia Database from PhysioNet...")
        download_mitdb(data_dir)

    records = list_records(data_dir)
    print(f"Found {len(records)} records.")

    rows, symbol_rows = [], []
    for name in records:
        info = inspect_record(data_dir, name)
        symbols = info.pop("symbol_counts")
        for sym, cnt in symbols.items():
            symbol_rows.append({"record": name, "symbol": sym, "count": cnt})
        rows.append(info)
        print(f"  {name}: {info['n_mapped_beats']} beats, "
              f"{info['n_nan_samples']} NaN samples, channels={info['channels']}")

    inventory = pd.DataFrame(rows)
    symbols_df = pd.DataFrame(symbol_rows)

    inventory.to_csv(metrics_dir / "dataset_inventory.csv", index=False)
    symbols_df.to_csv(metrics_dir / "annotation_symbol_counts.csv", index=False)

    # Class totals and imbalance
    totals = {c: int(inventory[f"n_{c}"].sum()) for c in AAMI_CLASSES}
    total_beats = sum(totals.values())
    class_summary = pd.DataFrame({
        "class": AAMI_CLASSES,
        "count": [totals[c] for c in AAMI_CLASSES],
        "proportion": [totals[c] / total_beats for c in AAMI_CLASSES],
    })
    class_summary.to_csv(metrics_dir / "aami_class_totals.csv", index=False)

    # Provenance for reproducibility
    provenance = {
        "dataset": cfg["dataset"]["name"],
        "version": cfg["dataset"]["version"],
        "url": cfg["dataset"]["url"],
        "n_records": len(records),
        "seed": cfg["seed"],
        "sampling_rate_hz": cfg["dataset"]["sampling_rate_hz"],
        "total_mapped_beats": total_beats,
        "excluded_annotations": int(inventory["n_excluded_annotations"].sum()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "wfdb": wfdb.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (metrics_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))

    print("\nAAMI class totals:")
    print(class_summary.to_string(index=False))
    print(f"\nSaved outputs to {metrics_dir}")


if __name__ == "__main__":
    main()
