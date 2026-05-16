"""
ARIA V1 - Phase 6.0: Predictive Information Existence Test

THE decisive experiment. Does extractable predictive structure exist in
the 32 features at all, BEFORE any RL? Reuses the exact feature engine,
walk-forward folds, and 2024+ held-out boundary used by every prior phase.

Targets (each evaluated POOLED and CONDITIONED on regime + session):
  1. dir_4h   : sign of forward 4-bar return        (classification, AUC)
  2. mag_4h   : forward 4-bar |return| top-tercile   (classification, AUC)
  3. vol_8h   : forward 8-bar realised volatility    (regression, IC)

Models: Logistic Regression (linear baseline), LightGBM, XGBoost.

PRIMARY METRIC: walk-forward Information Coefficient stability.
  IC = Spearman rank corr (out-of-sample prediction, realised target).
  A real signal has IC > 0 that PERSISTS across folds.
  Noise has IC that averages ~0 and flips sign across folds.

Verdict logic is pre-committed in DR006. This script only PRODUCES the
numbers - it does not soften them.

Near-zero compute: trees on ~138K x 32 train in seconds per fold.
Resumable not needed (whole run is minutes).
"""
import sys
import json
import warnings
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Aurum_Neural_Edge")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from aria.feature_engine_h1 import build_h1_feature_matrix
from aria.regime.train_hmm_h1 import REGIME_FEATURES_H1
import joblib

RESULTS_DIR = PROJECT_ROOT / "results" / "phase6_0"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Same walk-forward boundaries used since Phase 5.7
INITIAL_TRAIN_END = "2018-01-01"
TEST_WINDOW_YEARS = 1.0
N_FOLDS = 5
HELD_OUT_AFTER = "2024-01-01"   # NEVER used here. Enforced below.

FWD_DIR = 4     # forward bars for direction/magnitude
FWD_VOL = 8     # forward bars for realised vol


def make_targets(feat: pd.DataFrame, price_col: str):
    px = feat[price_col]
    fwd_ret = px.shift(-FWD_DIR) / px - 1.0
    dir_4h = (fwd_ret > 0).astype(int)
    mag = fwd_ret.abs()
    mag_4h = (mag > mag.quantile(0.667)).astype(int)
    logret = np.log(px / px.shift(1))
    vol_8h = logret.rolling(FWD_VOL).std().shift(-FWD_VOL)
    t = pd.DataFrame(
        {"dir_4h": dir_4h, "mag_4h": mag_4h, "vol_8h": vol_8h},
        index=feat.index,
    )
    return t


def walk_forward_folds(index: pd.DatetimeIndex):
    held = pd.Timestamp(HELD_OUT_AFTER)
    idx = index[index < held]
    start = pd.Timestamp(INITIAL_TRAIN_END)
    folds = []
    for k in range(N_FOLDS):
        tr_end = start + pd.DateOffset(years=k)
        te_start = tr_end
        te_end = tr_end + pd.DateOffset(years=int(TEST_WINDOW_YEARS))
        if te_end > idx[-1]:
            break
        folds.append((idx[0], tr_end, te_start, te_end))
    return folds


def fit_eval(Xtr, ytr, Xte, yte, kind):
    """Return out-of-sample IC and (AUC if classification)."""
    out = {}
    # Linear baseline
    if kind == "clf":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        m = LogisticRegression(max_iter=200)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        out["logreg_auc"] = roc_auc_score(yte, p) if yte.nunique() > 1 else np.nan
        out["logreg_ic"] = spearmanr(p, yte).correlation
    else:
        from sklearn.linear_model import LinearRegression
        m = LinearRegression()
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        out["linreg_ic"] = spearmanr(p, yte).correlation

    # LightGBM
    try:
        import lightgbm as lgb
        if kind == "clf":
            from sklearn.metrics import roc_auc_score
            m = lgb.LGBMClassifier(n_estimators=200, max_depth=4,
                                   learning_rate=0.05, verbose=-1)
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            out["lgbm_auc"] = roc_auc_score(yte, p) if yte.nunique() > 1 else np.nan
            out["lgbm_ic"] = spearmanr(p, yte).correlation
        else:
            m = lgb.LGBMRegressor(n_estimators=200, max_depth=4,
                                  learning_rate=0.05, verbose=-1)
            m.fit(Xtr, ytr)
            p = m.predict(Xte)
            out["lgbm_ic"] = spearmanr(p, yte).correlation
    except ImportError:
        out["lgbm_note"] = "lightgbm not installed"

    # XGBoost
    try:
        import xgboost as xgb
        if kind == "clf":
            from sklearn.metrics import roc_auc_score
            m = xgb.XGBClassifier(n_estimators=200, max_depth=4,
                                  learning_rate=0.05, verbosity=0,
                                  use_label_encoder=False, eval_metric="logloss")
            m.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            out["xgb_auc"] = roc_auc_score(yte, p) if yte.nunique() > 1 else np.nan
            out["xgb_ic"] = spearmanr(p, yte).correlation
        else:
            m = xgb.XGBRegressor(n_estimators=200, max_depth=4,
                                 learning_rate=0.05, verbosity=0)
            m.fit(Xtr, ytr)
            p = m.predict(Xte)
            out["xgb_ic"] = spearmanr(p, yte).correlation
    except ImportError:
        out["xgb_note"] = "xgboost not installed"

    return out


def summarise_ic(per_fold_ic):
    a = np.array([v for v in per_fold_ic if v is not None and not np.isnan(v)])
    if a.size == 0:
        return dict(mean=np.nan, std=np.nan, n_pos=0, n=0, stable=False)
    return dict(
        mean=float(a.mean()), std=float(a.std(ddof=1) if a.size > 1 else 0.0),
        n_pos=int((a > 0).sum()), n=int(a.size),
        stable=bool((a > 0).sum() >= max(3, int(0.8 * a.size)) and a.mean() > 0.0),
    )


def main():
    print("=" * 78)
    print("ARIA Phase 6.0 - Predictive Information Existence Test")
    print("=" * 78)

    print("\nBuilding H1 features (same engine as all prior phases)...")
    feat = build_h1_feature_matrix()
    price_col = "close" if "close" in feat.columns else (
        "Close" if "Close" in feat.columns else feat.columns[0])
    print(f"Features: {feat.shape}  price_col={price_col!r}")

    print("Labelling regimes (same HMM as prior phases)...")
    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    reg = pd.Series(
        hmm.predict(feat[REGIME_FEATURES_H1].values),
        index=feat.index).map(label_map)

    # session indicator: derive from existing session columns if present
    sess_cols = [c for c in feat.columns if c.lower().startswith("sess")]
    if sess_cols:
        session = feat[sess_cols].idxmax(axis=1).str.replace("sess_", "", regex=False)
    else:
        hour = feat.index.hour
        session = pd.Series(np.where(hour < 8, "ASIA",
                            np.where(hour < 13, "LONDON", "NY")), index=feat.index)

    tgt = make_targets(feat, price_col)

    feature_cols = [c for c in feat.columns
                    if c not in ("open", "high", "low", "close",
                                 "Open", "High", "Low", "Close", "volume", "Volume")]
    print(f"Predictor columns: {len(feature_cols)}")

    data = feat[feature_cols].join(tgt).join(reg.rename("regime"))
    data["session"] = session
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Usable rows after target/NaN drop: {len(data)}")

    folds = walk_forward_folds(data.index)
    print(f"Walk-forward folds (2024+ held out, untouched): {len(folds)}")

    targets = [("dir_4h", "clf"), ("mag_4h", "clf"), ("vol_8h", "reg")]
    report = {"folds": len(folds), "pooled": {}, "by_regime": {}, "by_session": {}}

    for tname, kind in targets:
        print(f"\n{'-'*78}\nTARGET: {tname}  ({kind})\n{'-'*78}")
        pooled_ic = {}
        for fi, (tr0, tr1, te0, te1) in enumerate(folds):
            tr = data.loc[tr0:tr1]
            te = data.loc[te0:te1]
            tr = tr[tr.index < tr1]
            te = te[(te.index >= te0) & (te.index < te1)]
            if len(tr) < 500 or len(te) < 200:
                continue
            Xtr, ytr = tr[feature_cols].values, tr[tname]
            Xte, yte = te[feature_cols].values, te[tname]
            res = fit_eval(Xtr, ytr, Xte, yte, kind)
            for k, v in res.items():
                if k.endswith("_ic") or k.endswith("_auc"):
                    pooled_ic.setdefault(k, []).append(v)
            ic_keys = [k for k in res if k.endswith("_ic")]
            line = "  fold %d  " % fi + "  ".join(
                f"{k}={res[k]:+.4f}" for k in res
                if isinstance(res.get(k), (int, float)) and not (
                    isinstance(res.get(k), float) and np.isnan(res[k])))
            print(line)
        report["pooled"][tname] = {
            k: summarise_ic(v) for k, v in pooled_ic.items() if k.endswith("_ic")
        }
        # also keep AUC means for clf
        if kind == "clf":
            for k, v in pooled_ic.items():
                if k.endswith("_auc"):
                    arr = np.array([x for x in v if x is not None and not np.isnan(x)])
                    report["pooled"][tname][k] = dict(
                        mean=float(arr.mean()) if arr.size else float("nan"),
                        n=int(arr.size))

    # Conditional: regime and session, best model (lgbm) IC only, pooled folds
    def conditional(group_col, store_key):
        print(f"\n{'='*78}\nCONDITIONAL by {group_col}\n{'='*78}")
        for tname, kind in targets:
            report[store_key].setdefault(tname, {})
            for gval, gdf in data.groupby(group_col):
                ics = []
                for (tr0, tr1, te0, te1) in folds:
                    tr = gdf.loc[tr0:tr1]
                    tr = tr[tr.index < tr1]
                    te = gdf.loc[te0:te1]
                    te = te[(te.index >= te0) & (te.index < te1)]
                    if len(tr) < 300 or len(te) < 100:
                        continue
                    r = fit_eval(tr[feature_cols].values, tr[tname],
                                 te[feature_cols].values, te[tname], kind)
                    ic = r.get("lgbm_ic", r.get("logreg_ic", r.get("linreg_ic")))
                    if ic is not None and not np.isnan(ic):
                        ics.append(ic)
                s = summarise_ic(ics)
                report[store_key][tname][str(gval)] = s
                flag = "STABLE+" if s["stable"] else "       "
                print(f"  {tname:8s} {str(gval):8s} {flag} "
                      f"meanIC={s['mean']:+.4f} pos={s['n_pos']}/{s['n']}")

    conditional("regime", "by_regime")
    conditional("session", "by_session")

    out = RESULTS_DIR / "phase6_0_results.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nFull machine-readable results: {out}")

    # ---- Pre-committed verdict (DR006) ----
    print(f"\n{'='*78}\nPRE-COMMITTED VERDICT (DR006 logic)\n{'='*78}")

    def any_stable(block, targets_subset=None):
        hits = []
        for tname, models in block.items():
            if targets_subset and tname not in targets_subset:
                continue
            for mk, s in models.items():
                if isinstance(s, dict) and s.get("stable"):
                    hits.append(f"{tname}:{mk} meanIC={s['mean']:+.4f}")
        return hits

    pooled_dir = any_stable(report["pooled"], {"dir_4h", "mag_4h"})
    pooled_vol = any_stable(report["pooled"], {"vol_8h"})
    cond_dir = []
    for blk in ("by_regime", "by_session"):
        for tname, groups in report[blk].items():
            if tname == "vol_8h":
                continue
            for g, s in groups.items():
                if s.get("stable"):
                    cond_dir.append(f"{blk}:{tname}:{g} meanIC={s['mean']:+.4f}")
    cond_vol = []
    for blk in ("by_regime", "by_session"):
        for g, s in report[blk].get("vol_8h", {}).items():
            if s.get("stable"):
                cond_vol.append(f"{blk}:vol_8h:{g} meanIC={s['mean']:+.4f}")

    if pooled_dir:
        print("VERDICT: STRONG (pooled directional/magnitude signal stable)")
        for h in pooled_dir:
            print("   ", h)
        print("-> Predictive structure exists. RL failure was architectural.")
        print("-> Proceed: supervised-edge + RL-execution redesign.")
    elif cond_dir:
        print("VERDICT: CONDITIONAL (directional signal only in some regimes/sessions)")
        for h in cond_dir:
            print("   ", h)
        print("-> Edge is conditional. Pooled RL diluted it. Redesign with")
        print("   conditional models gated by regime/session.")
    elif pooled_vol or cond_vol:
        print("VERDICT: VOLATILITY-ONLY (direction unpredictable, vol predictable)")
        for h in (pooled_vol + cond_vol):
            print("   ", h)
        print("-> No directional alpha here. Vol/risk-timing product possible.")
        print("-> STRATEGIC DECISION REQUIRED (not a failure, a pivot).")
    else:
        print("VERDICT: NULL")
        print("-> No stable predictive structure: pooled, conditional, or vol.")
        print("-> H1 + current 32 features is empty at detectable scale.")
        print("-> ARIA V1 CLOSED. Decision: microstructure/tick (V2) or stop.")
        print("-> (Owner pre-accepted this outcome. Report it. Do not tune.)")

    print(f"\n{'='*78}\nPhase 6.0 complete. Verdict above is the project's next fork.")
    print("=" * 78)


if __name__ == "__main__":
    main()