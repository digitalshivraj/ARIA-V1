"""
Smoke test for WalkForwardSplitter.
Loads real features and verifies:
  - n_folds folds are generated
  - Train sets expand monotonically
  - Test windows do not overlap
  - Held-out region (2024+) never appears in any test slice
"""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Aurum_Neural_Edge")

import pandas as pd
import joblib
from aria.data_pipeline import load_m1_data, resample_ohlcv
from aria.feature_engine import build_feature_matrix
from aria.regime.hmm_classifier import REGIME_FEATURES
from aria.diagnostics.walk_forward import WalkForwardSplitter, describe_splits

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
MODELS_DIR = PROJECT_ROOT / "models"

print("Loading data...")
df_m1 = load_m1_data()
df_m15 = resample_ohlcv(df_m1, "15min")
df_h1  = resample_ohlcv(df_m1, "1h")
df_d1  = resample_ohlcv(df_m1, "1D")
features = build_feature_matrix(df_m15, df_h1, df_d1)

print("Labelling regimes on full data...")
hmm, label_map = joblib.load(MODELS_DIR / "aria_hmm.pkl")
X = features[REGIME_FEATURES].values
states = hmm.predict(X)
labels = pd.Series(states, index=features.index).map(label_map)

# Default config: 5 folds, 1-year test windows, held-out after 2024-01-01
splitter = WalkForwardSplitter(
    initial_train_end="2018-01-01",
    test_window_years=1.0,
    n_folds=5,
    held_out_after="2024-01-01",
)

folds = splitter.split(features)
print("\n" + describe_splits(folds))

# Assertions
print("\nAssertions:")

assert len(folds) >= 4, f"Expected at least 4 folds, got {len(folds)}"
print(f"  >= 4 folds produced ({len(folds)})  PASS")

# Train sets must expand monotonically
prev = 0
for f in folds:
    assert f.n_train_bars > prev, f"Train set did not grow: fold {f.fold_id}"
    prev = f.n_train_bars
print(f"  train sets expand monotonically  PASS")

# Test windows must not overlap
prev_end = None
for f in folds:
    if prev_end is not None:
        assert f.test_start >= prev_end, \
            f"Fold {f.fold_id} test_start {f.test_start} overlaps previous test_end {prev_end}"
    prev_end = f.test_end
print(f"  test windows non-overlapping  PASS")

# Held-out region untouched
held_out_start = pd.Timestamp("2024-01-01")
for f in folds:
    assert f.test_end <= held_out_start, \
        f"Fold {f.fold_id} test_end {f.test_end} crosses held-out boundary"
print(f"  held-out region (2024+) untouched  PASS")

# iter_splits aligns features and labels correctly
print("\nVerifying iter_splits():")
for fold, ftr, ltr, fte, lte in splitter.iter_splits(features, labels):
    assert len(ftr) == fold.n_train_bars
    assert len(fte) == fold.n_test_bars
    assert len(ftr) == len(ltr)
    assert len(fte) == len(lte)
    print(f"  fold {fold.fold_id}: train={len(ftr):,} bars  test={len(fte):,} bars  "
          f"train_regimes={ltr.value_counts().to_dict()}  "
          f"test_regimes={lte.value_counts().to_dict()}")

print("\nALL WALK-FORWARD ASSERTIONS PASSED")