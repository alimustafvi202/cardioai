"""MIT-BIH data acquisition and per-record inspection."""
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from src.labels import AAMI_CLASSES, map_symbol


def download_mitdb(data_dir) -> Path:
    """Download the MIT-BIH Arrhythmia Database from PhysioNet via WFDB."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database("mitdb", dl_dir=str(data_dir))
    return data_dir


def list_records(data_dir) -> list:
    """Read record names from RECORDS or, if absent, downloaded .hea files."""
    data_dir = Path(data_dir)
    records_file = data_dir / "RECORDS"
    if records_file.exists():
        names = [r.strip() for r in records_file.read_text().splitlines() if r.strip()]
    else:
        names = sorted(path.stem for path in data_dir.glob("*.hea"))
    if not names:
        raise FileNotFoundError(
            f"No MIT-BIH RECORDS file or .hea records found in {data_dir}. "
            "Run download_mitdb() first."
        )
    if len(names) != 48:
        raise ValueError(f"Expected 48 MIT-BIH records, found {len(names)}.")
    return names


def inspect_record(data_dir, record_name: str) -> dict:
    """Inspect one record: signal metadata, NaN counts, and annotation mapping.

    Returns a dict of summary fields plus a 'symbol_counts' dict. The caller
    decides how to store the symbol counts.
    """
    base = str(Path(data_dir) / record_name)
    rec = wfdb.rdrecord(base)
    ann = wfdb.rdann(base, "atr")

    mapped = [map_symbol(s) for s in ann.symbol]
    beat_labels = [m for m in mapped if m is not None]
    class_counts = {c: beat_labels.count(c) for c in AAMI_CLASSES}

    return {
        "record": record_name,
        "fs_hz": int(rec.fs),
        "n_samples": int(rec.sig_len),
        "duration_s": round(rec.sig_len / rec.fs, 1),
        "channels": "|".join(rec.sig_name),
        "n_nan_samples": int(np.isnan(rec.p_signal).sum()),
        "n_annotations": len(ann.symbol),
        "n_mapped_beats": len(beat_labels),
        "n_excluded_annotations": sum(m is None for m in mapped),
        **{f"n_{c}": class_counts[c] for c in AAMI_CLASSES},
        "symbol_counts": pd.Series(ann.symbol).value_counts().to_dict(),
    }
