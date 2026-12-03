"""Dataset loading, validation, and CSV writing utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from hand_sign_ai.landmarks import FEATURE_COUNT

FEATURE_COLUMNS: tuple[str, ...] = tuple(f"f{i}" for i in range(FEATURE_COUNT))
CSV_HEADER: tuple[str, ...] = ("label", *FEATURE_COLUMNS)


@dataclass(frozen=True)
class HandSignDataset:
    """Validated in-memory feature matrix and string labels."""

    features: NDArray[np.float32]
    labels: NDArray[np.str_]

    @property
    def num_samples(self) -> int:
        return int(len(self.labels))

    @property
    def class_counts(self) -> dict[str, int]:
        values, counts = np.unique(self.labels, return_counts=True)
        return {str(label): int(count) for label, count in zip(values, counts)}


def load_dataset(data_path: Path | str) -> HandSignDataset:
    """Load and validate a landmark CSV dataset from disk."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Run data collection first to record samples."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at '{path}' is empty.")

    missing_columns = [col for col in CSV_HEADER if col not in df.columns]
    if missing_columns:
        preview = ", ".join(missing_columns[:5])
        raise ValueError(
            f"Dataset at '{path}' is missing required columns: {preview}."
        )

    features = df.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    labels = df["label"].astype(str).str.lower().to_numpy()

    if np.isnan(features).any():
        raise ValueError(f"Dataset at '{path}' contains NaN feature values.")

    return HandSignDataset(features=features, labels=labels)


class DatasetWriter:
    """Context-managed CSV writer that appends normalized landmark samples safely."""

    def __init__(self, data_path: Path | str) -> None:
        self.path = Path(data_path)
        self._file: IO[str] | None = None
        self._writer: Any | None = None

    def __enter__(self) -> DatasetWriter:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        if write_header:
            self._writer.writerow(CSV_HEADER)
            self._file.flush()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def write_sample(self, label: str, features: NDArray[np.floating[Any]]) -> None:
        """Append a single labeled 63-feature vector to the CSV file."""
        if self._writer is None or self._file is None:
            raise RuntimeError("DatasetWriter must be opened using a 'with' block.")

        clean_label = label.strip().lower()
        if not clean_label or not clean_label.isalnum():
            raise ValueError(f"Label must be alphanumeric, got {label!r}.")

        vector = np.asarray(features, dtype=np.float32).ravel()
        if vector.shape != (FEATURE_COUNT,):
            raise ValueError(
                f"Expected {FEATURE_COUNT} features, got shape {vector.shape}."
            )

        self._writer.writerow([clean_label, *vector.tolist()])

    def close(self) -> None:
        """Flush and close the underlying CSV file handle."""
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None
