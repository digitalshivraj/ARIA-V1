"""
ARIA V1 - Phase 6.0-AUDIT: Leakage Forensics

The corrected-v2 run produced directional AUC ~0.74 and every conditional
cell STABLE+. That is implausible for liquid H1 gold and is almost
certainly contemporaneous feature/target overlap, NOT alpha.

This script runs the original (suspect) configuration alongside three
controls. If the signal is real it survives all controls at a PLAUSIBLE
level (~0.54-0.60). If it is leakage it collapses to ~0.50.

Conditions evaluated for dir_4h (the load-bearing claim):
  A. SUSPECT      : features[t] -> target[t]   (reproduces the 0.74)
  B. LAGGED       : features[t-1] -> target[t] (decide pre-entry; honest)
  C. LAGGED+EMBARGO: B plus 24-bar train/test gap
  D. SHUFFLED     : B but train target permuted (MUST give AUC ~0.50)
  E. NO-OVERLAP   : C but drop close-derived contemporaneous features

Verdict is mechanical and printed at the end.
"""
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from aria.feature_engine_h1 import build_h1_feature_matrix
import joblib
from aria.regime.train_hmm_h1 import REGIME_FEATURES_H1

PRICE_COL = "h1_close"
FWD = 4
HELD_OUT_AFTER = "2024-01-01"
INITIAL_TRAIN_END = "2018-01-01"
N_FOLDS = 5
EMBARGO = 24

# Features that are functions of Close[t] (contemporaneous overlap risk)
CONTEMPORANEOUS = {
    "h1_return", "h1_volatility", "h1_atr", "h1_ema20", "h1_ema50",
    "h1_ema_cross", "h1_rsi", "d1_return", "d1_atr",
}
ALWAYS_EXCLUDE = {"h1_close", "h1_volume", "d1_close",
                  "dxy_close", "us10y_close"}


def folds(index):
    held = pd.Timestamp(HELD_OUT_AFTER)
    idx = index[index < held]
    start = pd.Timestamp(INITIAL_TRAIN_END)
    fs = []
    for k in range(N_FOLDS):
        tr_end = start + pd.DateOffset(years=k)
        te_end = tr_end + pd.DateOffset(years=1)
        if te_end > idx[-1]:
            break
        fs.append((idx[0], tr_end, tr_end, te_end))
    return fs


def evaluate(data, feat_cols, fs, lag=0, embargo=0,
             shuffle=False, seed=0):
    """Return list of out-of-sample AUCs across folds for dir target."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    aucs, ics = [], []
    for (a, b, c, d) in fs:
        tr = data.loc[a:b].copy()
        tr = tr[tr.index < b]
        te = data.loc[c:d].copy()
        te = te[(te.index >= c) & (te.index < d)]
        if embargo > 0 and len(tr) > embargo:
            tr = tr.iloc[:-embargo]
        if len(tr) < 2000 or len(te) < 500:
            continue
        Xtr = tr[feat_cols].values
        ytr = tr["dir_4h"].values.copy()
        Xte = te[feat_cols].values
        yte = te["dir_4h"].values
        if shuffle:
            rng.shuffle(ytr)
        m = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                               learning_rate=0.05, verbose=-1)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        if len(np.unique(yte)) > 1:
            aucs.append(roc_auc_score(yte, p))
            ics.append(spearmanr(p, yte).correlation)
    return np.array(aucs), np.array(ics)


def fmt(arr):
    if arr.size == 0:
        return "n/a"
    return f"mean={arr.mean():+.4f} min={arr.min():+.4f} " \
           f"max={arr.max():+.4f} n={arr.size}"


def main():
    print("=" * 78)
    print("ARIA Phase 6.0-AUDIT - Leakage Forensics on the dir_4h claim")
    print("=" * 78)

    feat = build_h1_feature_matrix()
    px = feat[PRICE_COL].astype(float)
    fwd_ret = px.shift(-FWD) / px - 1.0
    dir_4h = (fwd_ret > 0).astype(int)

    base = feat.copy()
    base["dir_4h"] = dir_4h

    pred_all = [c for c in feat.columns if c not in ALWAYS_EXCLUDE]
    pred_noov = [c for c in pred_all if c not in CONTEMPORANEOUS]

    fs = folds(base.index)
    print(f"\nFolds: {len(fs)}  | predictors(all)={len(pred_all)}  "
          f"predictors(no-overlap)={len(pred_noov)}")

    # ---- A: SUSPECT (reproduce 0.74) ----
    dA = base.dropna()
    A_auc, A_ic = evaluate(dA, pred_all, fs, lag=0, embargo=0)
    print(f"\n[A] SUSPECT  features[t]->target[t]      AUC {fmt(A_auc)}")

    # ---- B: LAGGED features by 1 bar ----
    lagged = feat.shift(1).copy()
    lagged["dir_4h"] = dir_4h
    dB = lagged.dropna()
    B_auc, B_ic = evaluate(dB, pred_all, fs, embargo=0)
    print(f"[B] LAGGED   features[t-1]->target[t]     AUC {fmt(B_auc)}")

    # ---- C: LAGGED + EMBARGO ----
    C_auc, C_ic = evaluate(dB, pred_all, fs, embargo=EMBARGO)
    print(f"[C] LAGGED+EMBARGO ({EMBARGO}-bar gap)        AUC {fmt(C_auc)}")

    # ---- D: SHUFFLED control (must be ~0.50) ----
    D_auc, D_ic = evaluate(dB, pred_all, fs, embargo=EMBARGO,
                           shuffle=True, seed=42)
    print(f"[D] SHUFFLED control (sanity)            AUC {fmt(D_auc)}")

    # ---- E: NO-OVERLAP features, lagged + embargo ----
    E_auc, E_ic = evaluate(dB, pred_noov, fs, embargo=EMBARGO)
    print(f"[E] NO-OVERLAP feats, lagged+embargo     AUC {fmt(E_auc)}")

    print(f"\n{'='*78}\nFORENSIC VERDICT\n{'='*78}")

    a = A_auc.mean() if A_auc.size else float("nan")
    b = B_auc.mean() if B_auc.size else float("nan")
    c = C_auc.mean() if C_auc.size else float("nan")
    d = D_auc.mean() if D_auc.size else float("nan")
    e = E_auc.mean() if E_auc.size else float("nan")

    print(f"  A suspect            : {a:+.4f}")
    print(f"  B lagged             : {b:+.4f}")
    print(f"  C lagged+embargo     : {c:+.4f}")
    print(f"  D shuffled (control) : {d:+.4f}   (MUST be ~0.50)")
    print(f"  E no-overlap         : {e:+.4f}")
    print()

    # Mechanical interpretation
    if not (0.46 <= d <= 0.54):
        print("  PIPELINE BROKEN: shuffled control is not ~0.50.")
        print("  There is train/test contamination independent of features.")
        print("  No verdict on edge is valid until this is fixed.")
    elif a - b > 0.08:
        print("  CONFIRMED LEAKAGE: AUC collapses when features are lagged.")
        print(f"  The {a:.2f} was contemporaneous feature/target overlap.")
        if c <= 0.545 and e <= 0.545:
            print("  After honest lag+embargo, directional edge ~ none.")
            print("  -> The RL-era conclusion stands: no directional alpha")
            print("     in H1+current features. Verdict reverts toward NULL.")
            print("  -> Volatility persistence is real but not directional.")
        elif c >= 0.55 or e >= 0.55:
            print("  BUT a smaller, plausible edge survives honest testing:")
            print(f"     lagged+embargo AUC = {c:+.4f}, no-overlap = {e:+.4f}")
            print("  -> This is the REAL finding. Modest, conditional edge")
            print("     worth a properly-controlled follow-up. NOT 0.74.")
    else:
        print("  Signal largely survives lagging. Investigate further -")
        print("  unexpected; re-audit target construction before trusting.")

    print(f"\n{'='*78}")
    print("Hold all conclusions to the honest (lagged+embargo) numbers.")
    print("=" * 78)


if __name__ == "__main__":
    main()