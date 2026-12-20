"""Fixed-length heartbeat segmentation around annotated R-peaks."""

import numpy as np


def segment_heartbeat(signal: np.ndarray, r_peak: int, fs: float,
                      before_s: float = 0.20, after_s: float = 0.40) -> np.ndarray | None:
    """Extract and pad a fixed window centered on an annotated beat."""
    signal = np.asarray(signal)
    before = int(round(before_s * fs))
    after = int(round(after_s * fs))
    start = r_peak - before
    end = r_peak + after
    if start < 0 or end > len(signal):
        return None
    return signal[start:end].copy()
