"""
ARIA V1 - Phase 6.0 (CORRECTED v2): Predictive Information Existence Test

Fixes vs first version (which produced an INVALID NULL on 239 rows):
  - Explicit price column = 'h1_close'. First run's heuristic grabbed
    'h1_return'; dividing returns-by-returns produced infinities and
    dropna() destroyed 138,622 of 138,861 rows.
  - HARD GUARD: aborts loudly if usable rows < MIN_USABLE. A verdict on
    degenerate input is forbidden by design.
  - Explicit session columns (sess_asian/london/ny/overlap).
  - Predictors exclude raw non-stationary LEVELS the targets derive from.

Targets (POOLED and CONDITIONED on regime + session):
  dir_4h : sign of forward 4-bar close return     (clf, AUC + IC)
  mag_4h : forward 4-bar |return| top tercile      (clf, AUC + IC)
  vol_8h : forward 8-bar realised volatility       (reg, IC)

PRIMARY METRIC: walk-forward Information Coefficient stability.
Verdict logic pre-committed in DR006. Script only produces numbers.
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

PRICE_COL = "h1_close"
MIN_USABLE = 50_000

INITIAL_TRAIN_END = "2018-01-01"
TEST_WINDOW_YEARS = 1
N_FOLDS = 5
HELD_OUT_AFTER = "2024-01-01"

FWD_DIR = 4
FWD_VOL = 8

EXCLUDE_AS_PREDICTOR = {
    "h1_close", "h1_volume", "d1_close", "dxy_close", "us10y_close",
}
SESSION_COLS = ["sess_asian", "sess_london", "sess_ny", "sess_overlap"]


def make_targets(feat):
    px = feat[PRICE_COL].astype(float)
    fwd_ret = px.shift(-FWD_DIR) / px - 1.0
    dir_4h = (fwd_ret > 0).astype(int)
    mag = fwd_ret.abs()
    mag_4h = (mag > mag.quantile(0.667)).astype(int)
    logret = np.log(px / px.shift(1))
    vol_8h = logret.rolling(FWD_VOL).std().shift(-FWD_VOL)
    return pd.DataFrame(
        {"dir_4h": dir_4h, "mag_4h": mag_4h, "vol_8h": vol_8h},
        index=feat.index)


def walk_forward_folds(index):
    held = pd.Timestamp(HELD_OUT_AFTER)
    idx = index[index < held]
    start = pd.Timestamp(INITIAL_TRAIN_END)
    folds = []
    for k in range(N_FOLDS):
        tr_end = start + pd.DateOffset(years=k)
        te_start = tr_end
        te_end = tr_end + pd.DateOffset(years=TEST_WINDOW_YEARS)
        if te_end > idx[-1]:
            break
        folds.append((idx[0], tr_end, te_start, te_end))
    return folds


def fit_eval(Xtr, ytr, Xte, yte, kind):
    out = {}
    if kind == "clf":
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        m = LogisticRegression(max_iter=300)
        m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
        out["logreg_auc"] = roc_auc_score(yte, p) if yte.nunique() > 1 else np.nan
        out["logreg_ic"] = spearmanr(p, yte).correlation
    else:
        from sklearn.linear_model import LinearRegression
        m = LinearRegression(); m.fit(Xtr, ytr); p = m.predict(Xte)
        out["linreg_ic"] = spearmanr(p, yte).correlation
    try:
        import lightgbm as lgb
        if kind == "clf":
            from sklearn.metrics import roc_auc_score
            m = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                                   learning_rate=0.05, verbose=-1)
            m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
            out["lgbm_auc"] = roc_auc_score(yte, p) if yte.nunique() > 1 else np.nan
            out["lgbm_ic"] = spearmanr(p, yte).correlation
        else:
            m = lgb.LGBMRegressor(n_estimators=300, max_depth=4,
                                  learning_rate=0.05, verbose=-1)
            m.fit(Xtr, ytr); p = m.predict(Xte)
            out["lgbm_ic"] = spearmanr(p, yte).correlation
    except ImportError:
        pass
    try:
        import xgboost as xgb
        if kind == "clf":
            from sklearn.metrics import roc_auc_score
            m = xgb.XGBClassifier(n_estimators=300, max_depth=4,
                                  learning_rate=0.05, verbosity=0,
                                  eval_metric="logloss")
            m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
            out["xgb_auc"] = roc_auc_score(yte, p) if yte.nunique() > 1 else np.nan
            out["xgb_ic"] = spearmanr(p, yte).correlation
        else:
            m = xgb.XGBRegressor(n_estimators=300, max_depth=4,
                                 learning_rate=0.05, verbosity=0)
            m.fit(Xtr, ytr); p = m.predict(Xte)
            out["xgb_ic"] = spearmanr(p, yte).correlation
    except ImportError:
        pass
    return out


def summarise_ic(ics):
    a = np.array([v for v in ics if v is not None and not np.isnan(v)])
    if a.size == 0:
        return dict(mean=float("nan"), std=float("nan"),
                    n_pos=0, n=0, stable=False)
    return dict(
        mean=float(a.mean()),
        std=float(a.std(ddof=1) if a.size > 1 else 0.0),
        n_pos=int((a > 0).sum()), n=int(a.size),
        stable=bool((a > 0).sum() >= max(3, int(0.8 * a.size))
                    and a.mean() > 0.0),
    )


def main():
    print("=" * 78)
    print("ARIA Phase 6.0 (CORRECTED v2) - Predictive Information Existence Test")
    print("=" * 78)

    feat = build_h1_feature_matrix()
    assert PRICE_COL in feat.columns, f"FATAL: {PRICE_COL} missing"
    print(f"\nFeatures: {feat.shape}  price_col={PRICE_COL!r} (explicit)")

    hmm, label_map = joblib.load(PROJECT_ROOT / "models" / "aria_hmm_h1.pkl")
    reg = pd.Series(hmm.predict(feat[REGIME_FEATURES_H1].values),
                    index=feat.index).map(label_map)

    sc = [c for c in SESSION_COLS if c in feat.columns]
    if sc:
        session = feat[sc].idxmax(axis=1).str.replace("sess_", "", regex=False)
    else:
        h = feat.index.hour
        session = pd.Series(np.where(h < 8, "asian",
                            np.where(h < 13, "london", "ny")),
                            index=feat.index)

    tgt = make_targets(feat)
    feature_cols = [c for c in feat.columns if c not in EXCLUDE_AS_PREDICTOR]
    print(f"Predictor columns: {len(feature_cols)}")

    data = feat[feature_cols].join(tgt).join(reg.rename("regime"))
    data["session"] = session
    before = len(data)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Rows: {before} -> {len(data)} after target/NaN drop")

    if len(data) < MIN_USABLE:
        print("\n" + "!" * 78)
        print(f"ABORT: only {len(data)} usable rows (need >= {MIN_USABLE}).")
        print("Instrument degenerate. NO VERDICT VALID. Harness/data bug.")
        print("!" * 78)
        sys.exit(1)
    print(f"GUARD PASSED: {len(data)} usable rows >= {MIN_USABLE}")

    folds = walk_forward_folds(data.index)
    print(f"Walk-forward folds (2024+ held out): {len(folds)}")
    assert len(folds) >= 3, "FATAL: too few folds"

    targets = [("dir_4h", "clf"), ("mag_4h", "clf"), ("vol_8h", "reg")]
    report = {"folds": len(folds), "usable_rows": len(data),
              "pooled": {}, "by_regime": {}, "by_session": {}}

    for tname, kind in targets:
        print(f"\n{'-'*78}\nTARGET: {tname} ({kind})\n{'-'*78}")
        acc = {}
        for fi, (a, b, c, d) in enumerate(folds):
            tr = data.loc[a:b]; tr = tr[tr.index < b]
            te = data.loc[c:d]; te = te[(te.index >= c) & (te.index < d)]
            if len(tr) < 2000 or len(te) < 500:
                print(f"  fold {fi}  SKIP (tr={len(tr)} te={len(te)})")
                continue
            r = fit_eval(tr[feature_cols].values, tr[tname],
                         te[feature_cols].values, te[tname], kind)
            for k, v in r.items():
                acc.setdefault(k, []).append(v)
            shown = "  ".join(f"{k}={r[k]:+.4f}" for k in sorted(r)
                              if isinstance(r[k], float) and not np.isnan(r[k]))
            print(f"  fold {fi}  tr={len(tr):>6} te={len(te):>5}  {shown}")
        report["pooled"][tname] = {}
        for k, v in acc.items():
            if k.endswith("_ic"):
                report["pooled"][tname][k] = summarise_ic(v)
            elif k.endswith("_auc"):
                arr = np.array([x for x in v
                                if not (x is None or np.isnan(x))])
                report["pooled"][tname][k] = dict(
                    mean=float(arr.mean()) if arr.size else float("nan"),
                    n=int(arr.size))

    def conditional(col, key):
        print(f"\n{'='*78}\nCONDITIONAL by {col}\n{'='*78}")
        for tname, kind in targets:
            report[key].setdefault(tname, {})
            for gv, g in data.groupby(col):
                ics = []
                for (a, b, c, d) in folds:
                    tr = g.loc[a:b]; tr = tr[tr.index < b]
                    te = g.loc[c:d]; te = te[(te.index >= c) & (te.index < d)]
                    if len(tr) < 1000 or len(te) < 250:
                        continue
                    r = fit_eval(tr[feature_cols].values, tr[tname],
                                 te[feature_cols].values, te[tname], kind)
                    ic = r.get("lgbm_ic",
                               r.get("logreg_ic", r.get("linreg_ic")))
                    if ic is not None and not np.isnan(ic):
                        ics.append(ic)
                s = summarise_ic(ics)
                report[key][tname][str(gv)] = s
                flag = "STABLE+" if s["stable"] else "       "
                print(f"  {tname:8s} {str(gv):9s} {flag} "
                      f"meanIC={s['mean']:+.4f} pos={s['n_pos']}/{s['n']}")

    conditional("regime", "by_regime")
    conditional("session", "by_session")

    out = RESULTS_DIR / "phase6_0_results.json"
    out.write_text(json.dumps(report, indent=2, default=str),
                   encoding="utf-8")
    print(f"\nMachine-readable results: {out}")

    print(f"\n{'='*78}\nPRE-COMMITTED VERDICT (DR006 logic)\n{'='*78}")

    def stable_hits(block, subset=None):
        h = []
        for tn, models in block.items():
            if subset and tn not in subset:
                continue
            for mk, s in models.items():
                if isinstance(s, dict) and s.get("stable"):
                    h.append(f"{tn}:{mk} meanIC={s['mean']:+.4f} "
                             f"pos={s['n_pos']}/{s['n']}")
        return h

    pooled_dir = stable_hits(report["pooled"], {"dir_4h", "mag_4h"})
    pooled_vol = stable_hits(report["pooled"], {"vol_8h"})
    cond_dir, cond_vol = [], []
    for blk in ("by_regime", "by_session"):
        for tn, groups in report[blk].items():
            for gv, s in groups.items():
                if s.get("stable"):
                    (cond_vol if tn == "vol_8h" else cond_dir).append(
                        f"{blk}:{tn}:{gv} meanIC={s['mean']:+.4f} "
                        f"pos={s['n_pos']}/{s['n']}")

    if pooled_dir:
        print("VERDICT: STRONG (pooled directional/magnitude signal stable)")
        for x in pooled_dir: print("   ", x)
        print("-> Predictive structure exists. RL failure was architectural.")
        print("-> Proceed: supervised-edge + RL-execution redesign.")
    elif cond_dir:
        print("VERDICT: CONDITIONAL (signal only in some regimes/sessions)")
        for x in cond_dir: print("   ", x)
        print("-> Edge is conditional. Pooled RL diluted it.")
        print("-> Redesign with conditional models gated by regime/session.")
    elif pooled_vol or cond_vol:
        print("VERDICT: VOLATILITY-ONLY (direction unpredictable, vol predictable)")
        for x in (pooled_vol + cond_vol): print("   ", x)
        print("-> No directional alpha. Vol/risk-timing product possible.")
        print("-> STRATEGIC DECISION REQUIRED (pivot, not failure).")
    else:
        print("VERDICT: NULL")
        print("-> No stable predictive structure pooled/conditional/vol.")
        print("-> H1 + current 32 features empty at detectable scale.")
        print("-> ARIA V1 CLOSED. Decision: microstructure/tick (V2) or stop.")
        print("-> (Owner pre-accepted. Report it. Do not tune.)")

    print(f"\n{'='*78}\nPhase 6.0 complete. Verdict ran on "
          f"{len(data)} valid rows.\n{'='*78}")


if __name__ == "__main__":
    main()