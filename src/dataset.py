"""Build fixed-length heartbeat datasets from WFDB records."""

from pathlib import Path

import numpy as np
import wfdb

from src.labels import AAMI_CLASSES, map_symbol
from src.preprocessing import butterworth_bandpass, z_normalize
from src.segmentation import segment_heartbeat


def load_record_dataset(data_dir, records, fs_hz: float = 360.0,
                        before_s: float = 0.20, after_s: float = 0.40,
                        channel: int = 0, filter_signal: bool = True):
    """Load mapped, fixed-length heartbeats and associated record names."""
    x, y, record_names = [], [], []
    data_dir = Path(data_dir)
    for record in records:
        base = str(data_dir / record)
        rec = wfdb.rdrecord(base)
        ann = wfdb.rdann(base, "atr")
        signal = rec.p_signal[:, channel]
        if filter_signal:
            signal = butterworth_bandpass(signal, fs=float(rec.fs))
        for sample, symbol in zip(ann.sample, ann.symbol):
            label = map_symbol(symbol)
            window = segment_heartbeat(signal, int(sample), fs_hz, before_s, after_s)
            if label is not None and window is not None:
                x.append(z_normalize(window))
                y.append(label)
                record_names.append(record)
    if not x:
        return np.empty((0, 0)), np.empty((0,), dtype=int), np.empty((0,), dtype=str)
    class_to_index = {name: index for index, name in enumerate(AAMI_CLASSES)}
    encoded_y = np.asarray([class_to_index[label] for label in y], dtype=np.int64)
    return np.asarray(x), encoded_y, np.asarray(record_names)
