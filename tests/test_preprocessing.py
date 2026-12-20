import numpy as np

from src.preprocessing import butterworth_bandpass, z_normalize
from src.segmentation import segment_heartbeat
from src.split import patient_split


def test_filter_and_normalize():
    fs = 360.0
    t = np.arange(fs)
    signal = np.sin(2 * np.pi * 1.0 * t / fs) + 0.2 * np.sin(2 * np.pi * 50 * t / fs)
    filtered = butterworth_bandpass(signal, fs)
    normalized = z_normalize(filtered)
    assert filtered.shape == signal.shape
    assert np.isfinite(normalized).all()
    assert abs(normalized.mean()) < 1e-10


def test_fixed_window_bounds():
    signal = np.arange(1000)
    assert segment_heartbeat(signal, 500, 360).shape == (216,)
    assert segment_heartbeat(signal, 10, 360) is None


def test_patient_split_no_overlap_and_paired_record_leakage():
    records = [str(i) for i in range(100, 120)]
    records += ["201", "202"]
    train, val, test = patient_split(records, seed=42)
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert ("201" in train) == ("202" in train)
    assert ("201" in val) == ("202" in val)
    assert ("201" in test) == ("202" in test)
