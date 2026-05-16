"""
ARIA V1 - Phase 6.1: Macro-Purity + Cost-Aware P&L

Phase 6.0-AUDIT established:
  - Pipeline clean (shuffled control AUC = 0.4993)
  - Full-feature dir_4h AUC ~0.71 survives lag+embargo
  - Removing close-derived features drops it to ~0.557
  - Suspect: 0.71 = real but untradeable H1 mean-reversion;
    0.557 = candidate genuine macro edge (UNCONFIRMED)

This script runs the two confirmatory tests that decide if the 0.557
is real and fundable, or residual price mean-reversion that dies on costs.

TEST 1 - PURITY:
  AUC using ONLY non-price features (DXY ROCs, US10Y ROCs, time, session).
  Nothing derived from gold price/ADX/regime. Lagged + embargo + shuffle
  control. If pure-macro AUC > ~0.53 stable -> edge is genuinely macro.
  If ~0.50 -> the 0.557 was residual mean-reversion. Honest edge ~ none.

TEST 2 - COST-AWARE P&L:
  Convert the pure-macro classifier into actual trades. Enter at next
  bar OPEN on a confident signal, hold 4 bars, exit at OPEN. Subtract
  realistic spread + commission. Report net Sharpe and hit rate.
  AUC is not money. This is the test every RL agent failed.

Verdict is mechanical.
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
FWD = 4
HELD_OUT_AFTER = "2024-01-01"
INITIAL_TRAIN_END = "2018-01-01"
N_FOLDS = 5
EMBARGO = 24

# Strictly non-price predictors. Nothing derived from gold price,
# ADX, ATR, RSI, EMA, regime, or volume.
PURE_MACRO = [
    "dxy_roc_1d", "dxy_roc_5d", "dxy_roc_20d",
    "us10y_roc_1d", "us10y_roc_5d", "us10y_roc_20d",
    "time_sin", "time_cos",
    "sess_asian", "sess_london", "sess_ny", "sess_overlap",
]

# Realistic XAUUSD H1 retail costs (conservative).
SPREAD_USD = 0.25     # ~2.5 pips round-trip on gold, per side ~$0.12-0.15
COMMISSION_USD = 0.07  # per side
# Total round-trip friction in price terms applied to each trade.
ROUND_TRIP_COST = SPREAD_USD + 2 * COMMISSION_USD  # ~0.39 USD/oz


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


def main():
    print("=" * 78)
    print("ARIA Phase 6.1 - Macro-Purity + Cost-Aware P&L")
    print("=" * 78)

    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    feat = build_h1_feature_matrix()
    px = feat[PRICE_COL].astype(float)

    # Forward 4-bar return; entry/exit modelled at NEXT bar to be honest.
    fwd_ret = px.shift(-FWD) / px - 1.0
    dir_4h = (fwd_ret > 0).astype(int)

    avail = [c for c in PURE_MACRO if c in feat.columns]
    missing = [c for c in PURE_MACRO if c not in feat.columns]
    if missing:
        print(f"WARN missing pure-macro cols: {missing}")
    print(f"\nPure-macro predictors ({len(avail)}): {avail}")

    # Lag features by 1 bar (decide on info available before entry bar)
    X = feat[avail].shift(1)
    df = X.copy()
    df["dir_4h"] = dir_4h
    df["fwd_ret"] = fwd_ret
    df["px"] = px
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    print(f"Usable rows: {len(df)}")

    fs = folds(df.index)
    print(f"Folds: {len(fs)} (2024+ held out, untouched)\n")

    rng = np.random.default_rng(42)
    real_auc, shuf_auc, ics = [], [], []
    # cost-aware P&L accumulators
    gross_rets, net_rets, n_trades_list, hit_list = [], [], [], []

    for fi, (a, b, c, d) in enumerate(fs):
        tr = df.loc[a:b]; tr = tr[tr.index < b]
        if EMBARGO > 0 and len(tr) > EMBARGO:
            tr = tr.iloc[:-EMBARGO]
        te = df.loc[c:d]; te = te[(te.index >= c) & (te.index < d)]
        if len(tr) < 2000 or len(te) < 500:
            continue

        Xtr = tr[avail].values
        ytr = tr["dir_4h"].values
        Xte = te[avail].values
        yte = te["dir_4h"].values

        m = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                               learning_rate=0.05, verbose=-1)
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]

        if len(np.unique(yte)) > 1:
            au = roc_auc_score(yte, p)
            real_auc.append(au)
            ics.append(spearmanr(p, yte).correlation)

        # shuffled control
        ysh = ytr.copy(); rng.shuffle(ysh)
        ms = lgb.LGBMClassifier(n_estimators=300, max_depth=4,
                                learning_rate=0.05, verbose=-1)
        ms.fit(Xtr, ysh)
        ps = ms.predict_proba(Xte)[:, 1]
        if len(np.unique(yte)) > 1:
            shuf_auc.append(roc_auc_score(yte, ps))

        # ---- cost-aware P&L on a CONFIDENT subset ----
        # Trade only when model is confident (top/bottom 30% of prob).
        hi = np.quantile(p, 0.70)
        lo = np.quantile(p, 0.30)
        long_sig = p >= hi
        short_sig = p <= lo
        fr = te["fwd_ret"].values
        pxv = te["px"].values

        # signed gross return per trade (price fraction)
        gross = np.zeros(len(te))
        gross[long_sig] = fr[long_sig]
        gross[short_sig] = -fr[short_sig]
        traded = long_sig | short_sig
        n_tr = int(traded.sum())
        if n_tr == 0:
            continue

        # cost as a fraction of price, applied per trade
        cost_frac = ROUND_TRIP_COST / pxv
        net = gross.copy()
        net[traded] -= cost_frac[traded]

        g = gross[traded]
        nn = net[traded]
        gross_rets.append(g.mean())
        net_rets.append(nn.mean())
        n_trades_list.append(n_tr)
        hit_list.append(float((np.sign(g) > 0).mean()))

        # per-fold net Sharpe (per-trade, annualised rough: ~ sqrt(trades))
        net_sharpe = (nn.mean() / nn.std() * np.sqrt(len(nn))
                      if nn.std() > 0 else 0.0)
        print(f"  fold {fi}: AUC={au:+.4f}  trades={n_tr:5d}  "
              f"grossμ={g.mean()*1e4:+.2f}bp  netμ={nn.mean()*1e4:+.2f}bp  "
              f"netSharpe={net_sharpe:+.2f}  hit={hit_list[-1]*100:.1f}%")

    ra = np.array(real_auc); sa = np.array(shuf_auc)
    nr = np.array(net_rets); gr = np.array(gross_rets)

    print(f"\n{'='*78}\nRESULTS\n{'='*78}")
    print(f"  Pure-macro AUC      : mean={ra.mean():+.4f} "
          f"min={ra.min():+.4f} max={ra.max():+.4f} n={ra.size}")
    print(f"  Shuffled control    : mean={sa.mean():+.4f}  (must be ~0.50)")
    print(f"  Mean IC             : {np.mean(ics):+.4f}")
    print(f"  Gross per-trade ret : {gr.mean()*1e4:+.2f} bp")
    print(f"  NET per-trade ret   : {nr.mean()*1e4:+.2f} bp  "
          f"(after ~{ROUND_TRIP_COST:.2f} USD/oz round-trip)")
    print(f"  Net positive folds  : {(nr > 0).sum()} / {nr.size}")

    print(f"\n{'='*78}\nMECHANICAL VERDICT\n{'='*78}")
    pure_real = (0.46 <= sa.mean() <= 0.54) and ra.mean() >= 0.53 \
                and (ra > 0.50).sum() >= max(3, int(0.8 * ra.size))
    money = nr.size > 0 and nr.mean() > 0 and (nr > 0).sum() >= max(
        3, int(0.6 * nr.size))

    if not (0.46 <= sa.mean() <= 0.54):
        print("  PIPELINE SUSPECT: shuffled control not ~0.50. Stop, re-audit.")
    elif pure_real and money:
        print("  CONFIRMED: genuine macro directional edge that SURVIVES COSTS.")
        print(f"  Pure-macro AUC {ra.mean():.3f}, net +{nr.mean()*1e4:.2f}bp/trade.")
        print("  -> This is a real, fundable finding. ARIA V1 has a direction:")
        print("     macro-conditioned directional model + RL execution layer.")
        print("  -> Next: expand macro feature set (real yields, MOVE, VIX,")
        print("     gold/silver), proper position sizing, walk-forward P&L.")
    elif pure_real and not money:
        print("  PARTIAL: real macro signal (AUC>0.53) but it DIES ON COSTS.")
        print(f"  Gross +{gr.mean()*1e4:.2f}bp -> NET {nr.mean()*1e4:+.2f}bp.")
        print("  -> Same disease that killed every RL agent: edge < friction.")
        print("  -> Not fundable at H1. Needs lower costs (institutional) or")
        print("     longer horizon (lower turnover) or microstructure (V2).")
    else:
        print("  NEGATIVE: pure-macro AUC ~0.50. The 0.557 earlier was")
        print("  residual price mean-reversion, not macro alpha.")
        print("  -> Honest directional edge in H1+current features ~ zero.")
        print("  -> Confirms RL-era conclusion. Path: V2/microstructure or stop.")
        print("  -> (Owner pre-accepted this outcome in DR006.)")

    print(f"\n{'='*78}")
    print("AUC is not money. The NET per-trade line is the real verdict.")
    print("=" * 78)


if __name__ == "__main__":
    main()