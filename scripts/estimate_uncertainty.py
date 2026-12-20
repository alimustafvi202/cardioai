"""Estimate held-out metric uncertainty by parametric bootstrap of the saved confusion matrix."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "metrics"


def main(seed=42, samples=10000):
    cnn = json.loads((OUT / "cnn_metrics.json").read_text())
    cm = np.asarray(cnn["confusion_matrix"], dtype=float)
    rng = np.random.default_rng(seed)
    accuracies = []
    macro_f1 = []
    for _ in range(samples):
        boot = np.vstack([rng.multinomial(int(row.sum()), row / row.sum()) for row in cm])
        accuracies.append(np.trace(boot) / boot.sum())
        values = []
        for i in range(boot.shape[0]):
            tp = boot[i, i]
            fp = boot[:, i].sum() - tp
            fn = boot[i, :].sum() - tp
            denom = 2 * tp + fp + fn
            values.append((2 * tp / denom) if denom else 0.0)
        macro_f1.append(float(np.mean(values)))
    def interval(values):
        values = np.asarray(values)
        return {"mean": float(values.mean()), "p2_5": float(np.quantile(values, .025)),
                "p97_5": float(np.quantile(values, .975))}
    (OUT / "uncertainty_bootstrap.json").write_text(json.dumps({
        "method": "row-wise multinomial bootstrap of aggregate test confusion matrix",
        "n_bootstrap": samples, "seed": seed,
        "accuracy": interval(accuracies), "macro_f1": interval(macro_f1),
        "warning": "Aggregate confusion-matrix bootstrap is not patient-clustered and is not a patient-level confidence interval.",
    }, indent=2))


if __name__ == "__main__":
    main()
