"""
ARIA V1 - Walk-Forward Fold Generator

Per ARIA_PHILOSOPHY.md Principle 4 (Statistical Significance):
single train/test splits are statistical malpractice. We use an
expanding-window walk-forward scheme.

Fold k (k = 0 .. n_folds-1):
    train: features[start_of_data .. train_end_k]
    test:  features[train_end_k .. train_end_k + test_window]

Each successive train_end_k advances by test_window. So:
  - The first fold has the smallest train set.
  - Each later fold trains on strictly more data (expanding window).
  - Test windows do not overlap.
  - 23 years of M15 data -> we can comfortably do 5+ folds with 1 year tests.

Default scheme for ARIA:
  - Initial train end: 2018-01-01 (15 years training data)
  - Test window: 1 year
  - Number of folds: 5  (2018-2023 tested)
  - Final fold leaves 2024-2026 as held-out OOS

Per Principle 2 (Reproducibility): fold definitions are deterministic.
Same inputs -> same folds, every time.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, List, Tuple

import pandas as pd


@dataclass
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train_bars: int
    n_test_bars: int

    def describe(self) -> str:
        return (
            f"Fold {self.fold_id}: "
            f"train {self.train_start.date()} -> {self.train_end.date()} "
            f"({self.n_train_bars:,} bars) | "
            f"test {self.test_start.date()} -> {self.test_end.date()} "
            f"({self.n_test_bars:,} bars)"
        )


class WalkForwardSplitter:
    """
    Expanding-window walk-forward generator.

    Parameters
    ----------
    initial_train_end : str or pd.Timestamp
        Date marking the end of the first fold's training set.
    test_window_years : float
        Length of each test window in years (default 1.0).
    n_folds : int
        How many folds to produce (default 5).
    held_out_after : str or pd.Timestamp or None
        If set, folds stop before this date. Anything after is reserved
        as final out-of-sample data and never appears in any test fold.
    min_train_bars : int
        Refuse to produce a fold whose training set is smaller than this.
    """

    def __init__(
        self,
        initial_train_end: str = "2018-01-01",
        test_window_years: float = 1.0,
        n_folds: int = 5,
        held_out_after: str = "2024-01-01",
        min_train_bars: int = 50_000,
    ):
        self.initial_train_end = pd.Timestamp(initial_train_end)
        self.test_window = pd.Timedelta(days=int(365.25 * test_window_years))
        self.n_folds = int(n_folds)
        self.held_out_after = pd.Timestamp(held_out_after) if held_out_after else None
        self.min_train_bars = int(min_train_bars)

    # ------------------------------------------------------------------
    def split(self, features: pd.DataFrame) -> List[Fold]:
        """
        Return a list of Fold objects describing the cuts to apply.

        Does NOT slice the DataFrame - it just produces the boundary
        timestamps so the same Fold can be applied to features and labels
        consistently.
        """
        if not isinstance(features.index, pd.DatetimeIndex):
            raise ValueError("features must have a DatetimeIndex")
        if not features.index.is_monotonic_increasing:
            raise ValueError("features index must be sorted ascending")

        data_start = features.index[0]
        data_end = features.index[-1]

        train_end = self.initial_train_end
        folds = []
        for k in range(self.n_folds):
            test_start = train_end
            test_end = test_start + self.test_window

            # Respect the held-out boundary
            if self.held_out_after is not None and test_end > self.held_out_after:
                break
            if test_end > data_end:
                break

            train_slice = features.loc[:train_end]
            test_slice = features.loc[test_start:test_end]
            n_train = len(train_slice)
            n_test = len(test_slice)

            if n_train < self.min_train_bars:
                # Skip folds where training data is too small
                train_end = test_end
                continue
            if n_test < 1000:
                # Skip folds with too little test data
                train_end = test_end
                continue

            folds.append(Fold(
                fold_id=k,
                train_start=data_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                n_train_bars=n_train,
                n_test_bars=n_test,
            ))

            train_end = test_end

        return folds

    # ------------------------------------------------------------------
    def iter_splits(
        self, features: pd.DataFrame, regime_labels: pd.Series
    ) -> Iterator[Tuple[Fold, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]]:
        """
        Generator yielding (fold, train_features, train_labels,
                            test_features,  test_labels).
        """
        for fold in self.split(features):
            train_features = features.loc[:fold.train_end].copy()
            test_features = features.loc[fold.test_start:fold.test_end].copy()

            train_labels = regime_labels.loc[train_features.index]
            test_labels = regime_labels.loc[test_features.index]

            yield fold, train_features, train_labels, test_features, test_labels


def describe_splits(folds: List[Fold]) -> str:
    lines = [f"Walk-forward plan: {len(folds)} folds"]
    for f in folds:
        lines.append("  " + f.describe())
    return "\n".join(lines)
