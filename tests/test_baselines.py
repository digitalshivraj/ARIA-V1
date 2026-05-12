"""
Smoke test for baseline agents.
Verifies the predict() interface and behavioral signatures of each baseline.
"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Aurum_Neural_Edge")
from aria.gym.trading_env import ARIATradingEnv
from aria.agents.baselines import get_all_baselines, IDX_EMA_CROSS, IDX_CLOSE


# ----------------------------------------------------------------------
# Build a synthetic 500-bar dataset with a clear regime change so the
# MA crossover has something to trigger on.
# ----------------------------------------------------------------------
n = 500
np.random.seed(0)

# Construct a price series with an uptrend then downtrend
trend_up = np.linspace(2000, 2050, n // 2)
trend_dn = np.linspace(2050, 1980, n - n // 2)
prices = np.concatenate([trend_up, trend_dn]) + np.random.randn(n) * 0.5

# Synthetic 20-feature matrix matching env expectations
feat = pd.DataFrame(np.zeros((n, 20)), columns=[f"f{i}" for i in range(20)])
# m15_ema_cross at column index 6 - flips sign halfway through
feat.iloc[:, IDX_EMA_CROSS] = np.concatenate([
    np.linspace(-1.0, 1.0, n // 2),
    np.linspace(1.0, -1.0, n - n // 2),
])
# m15_close at column index 8
feat.iloc[:, IDX_CLOSE] = prices

# Rename the close column so env can find it by name too
feat = feat.rename(columns={"f8": "m15_close"})

# Build a timestamp index so the env sees a 'Datetime' column
feat.index = pd.date_range("2024-01-01", periods=n, freq="15min", name="Datetime")

labels = pd.Series(["TREND"] * n, index=feat.index)

# ----------------------------------------------------------------------
# Run each baseline through the env and report action distribution + return
# ----------------------------------------------------------------------
results = []
for name, agent in get_all_baselines().items():
    agent.reset()
    env = ARIATradingEnv(feat, labels)
    obs, _ = env.reset()
    actions_taken = []
    done = False
    info = None
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        actions_taken.append(int(action))
        obs, reward, done, _, info = env.step(action)

    a = np.array(actions_taken)
    n_hold = int((a == 0).sum())
    n_buy  = int((a == 1).sum())
    n_sell = int((a == 2).sum())
    final_balance = info["balance"]
    pct_return = (final_balance - 10000.0) / 10000.0 * 100
    trades = info["trade_count"]
    results.append({
        "name": name,
        "trades": trades,
        "final_balance": final_balance,
        "return_pct": pct_return,
        "hold": n_hold,
        "buy":  n_buy,
        "sell": n_sell,
    })

# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
print(f"\nSynthetic 500-bar test (uptrend then downtrend)")
print(f"Start price 2000, mid 2050, end 1980")
print()
print(f"{'Agent':<14} {'Trades':>7} {'Return %':>10} {'HOLD':>6} {'BUY':>5} {'SELL':>5}")
print("-" * 50)
for r in results:
    print(f"{r['name']:<14} {r['trades']:>7} {r['return_pct']:>9.2f}% "
          f"{r['hold']:>6} {r['buy']:>5} {r['sell']:>5}")

print("\nBehavioural checks:")
do_nothing = next(r for r in results if r["name"] == "do_nothing")
random_a   = next(r for r in results if r["name"] == "random")
b_and_h    = next(r for r in results if r["name"] == "buy_and_hold")
ma_cross   = next(r for r in results if r["name"] == "ma_crossover")

assert do_nothing["trades"] == 0,            "DoNothing should never trade"
assert do_nothing["buy"] == 0 and do_nothing["sell"] == 0, "DoNothing must be 100% HOLD"
assert random_a["buy"] > 0 and random_a["sell"] > 0,       "Random must use BUY and SELL"
assert b_and_h["buy"] == 1,                  "BuyAndHold should issue exactly 1 BUY"
assert b_and_h["trades"] >= 1,               "BuyAndHold should open >=1 trade"
assert ma_cross["buy"] > 0 or ma_cross["sell"] > 0, "MA crossover should fire at the regime flip"

print("  DoNothing  - 0 trades, 100% HOLD .......... PASS")
print("  Random     - mixed actions ................ PASS")
print("  BuyAndHold - exactly 1 BUY, 1+ trade ...... PASS")
print("  MACrossover - fired on regime flip ........ PASS")
print("\nALL BASELINE ASSERTIONS PASSED")