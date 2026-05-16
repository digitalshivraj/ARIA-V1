"""
ARIA V1 - Phase 6.2 (FINAL): Multi-Horizon Low-Turnover Test

THE LAST V1 EXPERIMENT. Phase 6.1 proved high-turnover (4h hold) H1
directional trading dies on costs (net -2.24bp on +0.24bp gross).
Every prior phase tested HIGH turnover. The one untested regime is
LOW turnover, where gold's documented macro sensitivity actually lives
and where the spread is paid far less often.

Tests forward horizons: 24h (1 day), 72h (3 day), 120h (5 day).
For each:
  - Full-feature AUC (lagged + embargo)        [is there ANY structure]
  - Pure-macro AUC + shuffled control          [is it genuinely macro]
  - Cost-aware NET P&L after realistic friction [does it survive money]

Same forensic controls as 6.0-AUDIT / 6.1. Same clean pipeline
(shuffle control must stay ~0.50). Verdict is mechanical.

This is the final cheap unknown. After this, ARIA V1 gets a verdict:
fundable low-turnover pivot, or definitively closed.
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

PRICE_COL = "h1_close"
HELD_OUT_AFTER = "2024-01-01"
INITIAL_TRAIN_END = "2018-01-01"
N_FOLDS = 5
EMBARGO = 48

HORIZONS = [24, 72, 120]   # bars (hours): 1d, 3d, 5d

PURE_MACRO = [
    "dxy_roc_1d", "dxy_roc_5d", "dxy_roc_20d",
    "us10y_roc_1d", "us10y_roc_5d", "us10y_roc_20d",
    "time_sin", "time_cos",
    "sess_asian", "sess_london", "sess_ny", "sess_overlap",
]
ALWAYS_EXCLUDE = {"h1_close", "h1_volume", "d1_close",
                  "dxy_close", "us10y_close"}

SPREAD_USD = 0.25
COMMISSION_USD = 0.07
ROUND_TRIP_COST = SPREAD_USD + 2 * COMMISSION_USD   # ~0.39 USD/oz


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


def run_horizon(feat, px, fs, H):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    fwd_ret = px.shift(-H) / px - 1.0
    y = (fwd_ret > 0).astype(int)

    pred_all = [c for c in feat.columns if c not in ALWAYS_EXCLUDE]
    pred_macro = [c for c in PURE_MACRO if c in feat.columns]

    Xall = feat[pred_all].shift(1)
    Xmac = feat[pred_macro].shift(1)

    base = pd.DataFrame(index=feat.index)
    base["y"] = y
    base["fwd"] = fwd_ret
    base["px"] = px
    full = base.join(Xall).replace([np.inf, -np.inf], np.nan).dropna()
    mac = base.join(Xmac).replace([np.inf, -np.inf], np.nan).dropna()

    rng = np.random.default_rng(42)
    full_auc, mac_auc, shuf_auc = [], [], []
    net_rets, gross_rets, npos = [], [], 0

    for (a, b, c, d) in fs:
        # FULL features
        tr = full.loc[a:b]; tr = tr[tr.index < b]
        if len(tr) > EMBARGO:
            tr = tr.iloc[:-EMBARGO]
        te = full.loc[c:d]; te = te[(te.index >= c) & (te.index < d)]
        if len(tr) < 1500 or len(te) < 400:
            continue
        m = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                               learning_rate=0.05, verbose=-1)
        m.fit(tr[pred_all].values, tr["y"].values)
        p = m.predict_proba(te[pred_all].values)[:, 1]
        if te["y"].nunique() > 1:
            full_auc.append(roc_auc_score(te["y"], p))

        # PURE MACRO
        trm = mac.loc[a:b]; trm = trm[trm.index < b]
        if len(trm) > EMBARGO:
            trm = trm.iloc[:-EMBARGO]
        tem = mac.loc[c:d]; tem = tem[(tem.index >= c) & (tem.index < d)]
        if len(trm) < 1500 or len(tem) < 400:
            continue
        mm = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                                learning_rate=0.05, verbose=-1)
        mm.fit(trm[pred_macro].values, trm["y"].values)
        pm = mm.predict_proba(tem[pred_macro].values)[:, 1]
        if tem["y"].nunique() > 1:
            mac_auc.append(roc_auc_score(tem["y"], pm))

        ysh = trm["y"].values.copy(); rng.shuffle(ysh)
        ms = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                                learning_rate=0.05, verbose=-1)
        ms.fit(trm[pred_macro].values, ysh)
        ps = ms.predict_proba(tem[pred_macro].values)[:, 1]
        if tem["y"].nunique() > 1:
            shuf_auc.append(roc_auc_score(tem["y"], ps))

        # COST-AWARE P&L on FULL model (best case), confident subset,
        # NON-OVERLAPPING trades (turnover = 1 per H bars)
        hi = np.quantile(p, 0.70); lo = np.quantile(p, 0.30)
        sig = np.where(p >= hi, 1, np.where(p <= lo, -1, 0))
        fr = te["fwd"].values
        pxv = te["px"].values
        # enforce non-overlap: step through every H bars only
        idx_take = list(range(0, len(te), H))
        g_list, n_list = [], []
        for i in idx_take:
            if sig[i] == 0:
                continue
            g = sig[i] * fr[i]
            ncost = ROUND_TRIP_COST / pxv[i]
            g_list.append(g)
            n_list.append(g - ncost)
        if not n_list:
            continue
        g_arr = np.array(g_list); n_arr = np.array(n_list)
        gross_rets.append(g_arr.mean())
        net_rets.append(n_arr.mean())
        if n_arr.mean() > 0:
            npos += 1

    return dict(
        full_auc=np.array(full_auc), mac_auc=np.array(mac_auc),
        shuf_auc=np.array(shuf_auc), net=np.array(net_rets),
        gross=np.array(gross_rets), npos=npos)


def main():
    print("=" * 78)
    print("ARIA Phase 6.2 (FINAL) - Multi-Horizon Low-Turnover Test")
    print("=" * 78)

    feat = build_h1_feature_matrix()
    px = feat[PRICE_COL].astype(float)
    fs = folds(feat.index)
    print(f"\nFolds: {len(fs)}  | horizons (hours): {HORIZONS}")
    print(f"Round-trip cost: ~{ROUND_TRIP_COST:.2f} USD/oz\n")

    summary = {}
    for H in HORIZONS:
        days = H / 24
        print(f"{'-'*78}")
        print(f"HORIZON {H}h (~{days:.0f} day{'s' if days>1 else ''})")
        print(f"{'-'*78}")
        r = run_horizon(feat, px, fs, H)
        fa = r["full_auc"]; ma = r["mac_auc"]; sa = r["shuf_auc"]
        nr = r["net"]; gr = r["gross"]
        print(f"  Full-feature AUC : mean={fa.mean():+.4f} "
              f"min={fa.min():+.4f} max={fa.max():+.4f}" if fa.size
              else "  Full-feature AUC : n/a")
        print(f"  Pure-macro AUC   : mean={ma.mean():+.4f} "
              f"min={ma.min():+.4f} max={ma.max():+.4f}" if ma.size
              else "  Pure-macro AUC   : n/a")
        print(f"  Shuffled control : mean={sa.mean():+.4f}  (~0.50 ok)"
              if sa.size else "  Shuffled control : n/a")
        print(f"  Gross/trade      : {gr.mean()*1e4:+.2f} bp" if gr.size
              else "  Gross/trade      : n/a")
        print(f"  NET/trade        : {nr.mean()*1e4:+.2f} bp  "
              f"(non-overlap, {nr.size} folds)" if nr.size
              else "  NET/trade        : n/a")
        print(f"  Net positive folds: {r['npos']}/{nr.size}\n" if nr.size
              else "")
        summary[H] = r

    print(f"{'='*78}\nFINAL MECHANICAL VERDICT - ARIA V1\n{'='*78}")
    any_fundable = False
    for H, r in summary.items():
        ma = r["mac_auc"]; sa = r["shuf_auc"]
        fa = r["full_auc"]; nr = r["net"]
        clean = sa.size and 0.46 <= sa.mean() <= 0.54
        macro_real = ma.size and ma.mean() >= 0.53 and \
            (ma > 0.50).sum() >= max(3, int(0.8 * ma.size))
        money = nr.size and nr.mean() > 0 and \
            r["npos"] >= max(3, int(0.6 * nr.size))
        tag = f"{H}h"
        if not clean:
            print(f"  [{tag}] PIPELINE SUSPECT (shuffle "
                  f"{sa.mean() if sa.size else float('nan'):.3f}) - ignore.")
        elif macro_real and money:
            print(f"  [{tag}] FUNDABLE: pure-macro AUC {ma.mean():.3f}, "
                  f"NET +{nr.mean()*1e4:.2f}bp. Real low-turnover edge.")
            any_fundable = True
        elif money and fa.size and fa.mean() >= 0.53:
            print(f"  [{tag}] CANDIDATE: full-feature NET "
                  f"+{nr.mean()*1e4:.2f}bp but macro-purity weak "
                  f"({ma.mean() if ma.size else float('nan'):.3f}). "
                  f"Edge exists but source unclear - needs purity work.")
            any_fundable = True
        else:
            print(f"  [{tag}] NEGATIVE: macroAUC "
                  f"{ma.mean() if ma.size else float('nan'):.3f}, "
                  f"NET {nr.mean()*1e4 if nr.size else float('nan'):+.2f}bp. "
                  f"No edge that survives costs.")

    print(f"\n{'='*78}")
    if any_fundable:
        print("VERDICT: ARIA V1 has a surviving low-turnover direction.")
        print("-> Pivot V1 to the fundable horizon. Expand macro features")
        print("   (real yields, MOVE, VIX, gold/silver). Proper walk-forward")
        print("   P&L + position sizing next. RL only for execution later.")
    else:
        print("VERDICT: ARIA V1 CLOSED. No directional edge survives costs")
        print("at ANY tested horizon (4h, 1d, 3d, 5d) with current features.")
        print("This is the definitive, forensically-verified negative result.")
        print("-> Decision is now V2 (microstructure/tick, months, data cost)")
        print("   or stop. Both legitimate. Owner pre-accepted (DR006).")
        print("-> The infrastructure and methodology are the durable assets.")
    print("=" * 78)
    print("AUC is not money. The NET/trade lines are the verdict.")
    print("This was the final V1 experiment. No further H1/daily tests.")
    print("=" * 78)


if __name__ == "__main__":
    main()