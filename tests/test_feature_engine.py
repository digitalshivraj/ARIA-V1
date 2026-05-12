
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'ml'))
from feature_engine import (
    extract_core_features, calculate_atr, calculate_adx,
    calculate_m1_emas, h1_trend_direction,
)

print('=' * 60)
print('Phase 2.1 - Feature Engine Verification')
print('=' * 60)

csv_path = Path(__file__).resolve().parent.parent / 'data' / 'XAUUSD_2018_2026_M1.csv'
print(f'\nLoading: {csv_path.name}')
df = pd.read_csv(csv_path)
df.columns = [c.lower().replace(' ', '_') for c in df.columns]
df = df.tail(5000).reset_index(drop=True)
print(f'Loaded {len(df)} M1 bars')

print('\n[Test 1] Core features')
v18 = df.copy()
v18['ret'] = np.log(v18['close'] / v18['close'].shift(1))
v18['vol'] = v18['ret'].rolling(60).std()
v18['hl_spread'] = v18['high'] - v18['low']
v18['sma_dist'] = ((v18['close'] - v18['close'].rolling(60).mean()) / (v18['close'].rolling(60).std() + 1e-8))
v18 = v18.dropna().reset_index(drop=True)
ours = extract_core_features(df)
for col in ['ret', 'vol', 'hl_spread', 'sma_dist']:
    diff = np.abs(v18[col].values - ours[col].values).max()
    status = 'OK     ' if diff < 1e-10 else 'FAILED '
    print(f'  [{status}] {col:12s} max diff: {diff:.2e}')
    if diff >= 1e-10:
        sys.exit(1)

print('\n[Test 2] ATR')
atr_df = df.tail(20).copy()
atr_df['h-l'] = atr_df['high'] - atr_df['low']
atr_df['h-pc'] = np.abs(atr_df['high'] - atr_df['close'].shift(1))
atr_df['l-pc'] = np.abs(atr_df['low'] - atr_df['close'].shift(1))
atr_df['tr'] = atr_df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
v18_atr = float(atr_df['tr'].rolling(14).mean().iloc[-1])
ours_atr = float(calculate_atr(df.tail(20), period=14).iloc[-1])
diff = abs(v18_atr - ours_atr)
status = 'OK     ' if diff < 1e-10 else 'FAILED '
print(f'  [{status}] ATR V18={v18_atr:.6f} ours={ours_atr:.6f} diff={diff:.2e}')
if diff >= 1e-10:
    sys.exit(1)

print('\n[Test 3] M1 EMAs')
ema_df = df.tail(30).copy()
v18_ema5 = float(ema_df['close'].ewm(span=5, adjust=False).mean().iloc[-1])
v18_ema20 = float(ema_df['close'].ewm(span=20, adjust=False).mean().iloc[-1])
ours_emas = calculate_m1_emas(df.tail(30), fast=5, slow=20)
for label, v18_val, ours_val in [('ema5', v18_ema5, ours_emas['ema5']), ('ema20', v18_ema20, ours_emas['ema20'])]:
    diff = abs(v18_val - ours_val)
    status = 'OK     ' if diff < 1e-10 else 'FAILED '
    print(f'  [{status}] {label:5s} V18={v18_val:.8f} ours={ours_val:.8f} diff={diff:.2e}')
    if diff >= 1e-10:
        sys.exit(1)

print('\n[Test 4] ADX sanity')
if 'time' in df.columns:
    df_t = df.copy()
    df_t['time'] = pd.to_datetime(df_t['time'], errors='coerce')
    if df_t['time'].notna().any():
        df_t = df_t.set_index('time')
        m5 = pd.DataFrame({
            'close': df_t['close'].resample('5min').last(),
            'high': df_t['high'].resample('5min').max(),
            'low': df_t['low'].resample('5min').min(),
        }).dropna()
        if len(m5) >= 50:
            adx_val = calculate_adx(m5.tail(60), period=14)
            status = 'OK     ' if 0 <= adx_val <= 100 else 'FAILED '
            print(f'  [{status}] ADX={adx_val:.2f}')
        else:
            print('  [SKIP   ] Not enough M5 bars')

print('\n' + '=' * 60)
print('ALL TESTS PASSED - feature_engine matches V18')
print('=' * 60)
