"""Signal-quality and filtering utilities for MIT-BIH ECG records."""

import numpy as np
from scipy.signal import butter, filtfilt


def butterworth_bandpass(signal: np.ndarray, fs: float, low_hz: float = 0.5,
                         high_hz: float = 40.0, order: int = 4) -> np.ndarray:
    """Apply zero-phase Butterworth band-pass filtering."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if not np.isfinite(signal).all():
        raise ValueError("signal contains NaN or infinite values")
    nyquist = fs / 2.0
    if not 0 < low_hz < high_hz < nyquist:
        raise ValueError("filter frequencies must satisfy 0 < low < high < Nyquist")
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist],
                 btype="bandpass", output="sos")
    from scipy.signal import sosfiltfilt
    return sosfiltfilt(sos, signal)


def remove_baseline(signal: np.ndarray, fs: float, cutoff_hz: float = 0.5) -> np.ndarray:
    """Remove baseline wander with a zero-phase high-pass filter."""
    nyquist = fs / 2.0
    if not 0 < cutoff_hz < nyquist:
        raise ValueError("cutoff_hz must be between zero and Nyquist")
    sos = butter(3, cutoff_hz / nyquist, btype="highpass", output="sos")
    from scipy.signal import sosfiltfilt
    return sosfiltfilt(sos, np.asarray(signal, dtype=np.float64))


def z_normalize(window: np.ndarray) -> np.ndarray:
    """Z-normalize a heartbeat; return zeros for a constant window."""
    window = np.asarray(window, dtype=np.float64)
    std = float(np.std(window))
    if std <= np.finfo(np.float64).eps:
        return np.zeros_like(window)
    return (window - np.mean(window)) / std
