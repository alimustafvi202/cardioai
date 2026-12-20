# CardioExplain AI

Explainable Deep Learning for Patient-Independent ECG Arrhythmia Classification.

This software-only research project uses the MIT-BIH Arrhythmia Database to develop a reproducible AAMI five-class ECG heartbeat classification framework. It does not require hardware or make clinical deployment claims.

## Research objectives

- Download and inspect MIT-BIH records through WFDB.
- Preprocess and segment annotated heartbeats into fixed-length windows.
- Split records at patient/record-group level to prevent record leakage.
- Train a 1D-CNN and LSTM comparator.
- Evaluate with patient-independent test data and one-vs-rest specificity.
- Implement 1D Grad-CAM and Integrated Gradients.
- Provide a Streamlit research demonstration.

## Requirements

- Python 3.10+
- PyTorch
- WFDB
- NumPy, pandas, SciPy
- scikit-learn
- Matplotlib, Seaborn
- Streamlit
- Optional: Captum

## Installation

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python scripts/phase1_inventory.py
```

## Google Colab

```python
!pip install -q -r requirements.txt
!python scripts/phase1_inventory.py
```

Run dataset-dependent experiments from the project root. GPU is optional.

## Dataset acquisition

`scripts/phase1_inventory.py` downloads MIT-BIH using WFDB and writes record, annotation-symbol, class-count, and provenance outputs to `outputs/metrics/`. The project excludes non-beat annotation symbols. Data is never relabeled or moved between partitions to improve test coverage.

## Project structure

- `src/`: loading, preprocessing, segmentation, splitting, datasets, models, training, evaluation and explainability.
- `scripts/`: reproducibility and inventory scripts.
- `dashboard/app.py`: Streamlit demonstration.
- `research_paper/`: IEEE-style manuscript and references.
- `tests/`: unit and leakage tests.
- `outputs/`: metrics and figures.
- `models/`: trained checkpoints.

## Preprocessing

The initial fixed window is 0.20 s before plus 0.40 s after an annotation (216 samples at 360 Hz). Apply band-pass filtering and z-normalization consistently. Test-set preprocessing decisions must not use test-set statistics.

## Patient-independent splitting

Use `src/split.py`. Records 201 and 202 form a paired record group and must remain together. Individual heartbeat samples must not be randomly shuffled across partitions.

## Training and evaluation

Use the modular PyTorch models in `src/models/`, `src/training.py`, and `src/evaluation.py`. Save checkpoints under `models/`. Evaluation reports only actual executed-experiment outputs; no performance claims or fabricated metrics are included.

## Explainability

`src/explainability.py` implements 1D Grad-CAM and Integrated Gradients with a zero baseline. Attribution maps are interpretive and must not be described as proof of physiological causality.

## Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard is a research demonstration, not a clinical diagnostic application.

## Limitations

- Paired recordings and class coverage should be documented for each executed split.
- Minority-class performance may be unstable.
- Attribution does not establish physiological causality.
- Trained weights and manuscript results are only valid after an actual experiment run.

## Actual executed results

An CPU-only real-data patient-independent run completed for 1D-CNN and LSTM:

- 1D-CNN: accuracy 0.6742; macro-F1 0.4397.
- LSTM: accuracy 0.4282; macro-F1 0.2622.
- Focal loss (50 epochs requested; patience 8): accuracy 0.5800; macro-F1 0.4202.
- 50-epoch-request controlled ablations and 10,000-sample aggregate bootstrap uncertainty are recorded under `outputs/metrics/`.

These values are loaded from `outputs/metrics/cnn_metrics.json` and `outputs/metrics/lstm_metrics.json`, not fabricated. Generated figures are under `outputs/figures/`. Minority-class limitations and the absence of GPU execution should be considered in reporting.
The focal-loss and ablation runs request 50 epochs with early stopping, but remain CPU-only and should be repeated with independent seeds and tuned budgets for strong comparative claims.

## References

- Moody and Mark, “The impact of the MIT-BIH Arrhythmia Database,” IEEE Engineering in Medicine and Biology Magazine, 2001.
- Goldberger et al., “PhysioBank, PhysioToolkit, and PhysioNet,” Circulation, 2000.
