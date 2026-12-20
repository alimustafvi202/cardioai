"""Patient-level MIT-BIH record splitting."""

import random
from typing import Iterable


# 201 and 202 are paired recordings and must remain in one partition.
PAIRED_RECORDS = {"201", "202"}


def record_groups(records: Iterable[str]) -> list[list[str]]:
    remaining = set(records)
    groups: list[list[str]] = []
    if PAIRED_RECORDS.issubset(remaining):
        groups.append(sorted(PAIRED_RECORDS))
        remaining -= PAIRED_RECORDS
    groups.extend([[record] for record in sorted(remaining)])
    return groups


def patient_split(records: Iterable[str], seed: int = 42,
                  train_fraction: float = 0.70,
                  val_fraction: float = 0.15) -> tuple[list[str], list[str], list[str]]:
    """Split record groups without leakage (patient or paired-record leakage)."""
    groups = record_groups(records)
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_train = int(round(len(groups) * train_fraction))
    n_val = int(round(len(groups) * val_fraction))
    train_groups = groups[:n_train]
    val_groups = groups[n_train:n_train + n_val]
    test_groups = groups[n_train + n_val:]
    flatten = lambda partition: [record for group in partition for record in group]
    return flatten(train_groups), flatten(val_groups), flatten(test_groups)
