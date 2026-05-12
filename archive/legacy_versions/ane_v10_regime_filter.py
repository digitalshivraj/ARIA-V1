import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
import warnings

# Suppress minor warnings for a clean console
warnings.filterwarnings("ignore")

print("Initializing ANE Tier-2 Regime Detection Matrix...")
print("Loading HMM Probabilistic Engine...")

# 1. Load the Raw Gold History
try:
    df = pd.read_csv("XAUUSD_M1_Tier1_Data.csv")
except FileNotFoundError:
    print("[!] Error: XAUUSD_M1_Tier1_Data.csv not found.")
    quit()

# 2. Advanced Feature Engineering for the AI
print("Calculating Log Returns and Rolling Volatility...")
# Institutions use Log Returns, not standard percentages, for accuracy
df['log_return'] = np.log(df['close'] / df['close'].shift(1))

# Calculate Volatility over a 60-minute window
df['volatility'] = df['log_return'].rolling(window=60).std()

# 3. The Hurst Exponent (Fractal Memory Math)
print("Calculating Fractal Memory (Hurst Exponent)...")
def get_hurst(series, max_lag=20):
    """Calculates the Hurst Exponent mathematically without external libraries."""
    lags = range(2, max_lag)
    tau = [np.sqrt(np.std(np.subtract(series[lag:], series[:-lag]))) for lag in lags]
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return poly[0] * 2.0

# Apply Hurst over a rolling 120-minute window
df['hurst'] = df['close'].rolling(window=120).apply(lambda x: get_hurst(x.values), raw=False)

# Clean the matrix of empty start rows
df.dropna(inplace=True)

# 4. Constructing the Hidden Markov Model
print("\nIgniting Hidden Markov Model. Training states... (Please wait)")
# We feed the AI the Returns, Volatility, and Hurst Exponent
features = np.column_stack([df['log_return'], df['volatility'], df['hurst']])

# We tell the HMM there are exactly 2 hidden regimes in the market
hmm_model = GaussianHMM(n_components=2, covariance_type="full", n_iter=1000, random_state=42)
hmm_model.fit(features)

# The AI predicts exactly which state every single minute belonged to
df['regime_state'] = hmm_model.predict(features)

print("--- HMM TRAINING COMPLETE ---")

# 5. Decrypt the AI's Logic
state_0_vol = df[df['regime_state'] == 0]['volatility'].mean()
state_1_vol = df[df['regime_state'] == 1]['volatility'].mean()

print("\n--- ANE REGIME DECRYPTION ---")
if state_0_vol > state_1_vol:
    print("State 0: HIGH VOLATILITY / CHOP (Autoencoder KILL ZONE)")
    print("State 1: LOW VOLATILITY / TREND (System HALT)")
else:
    print("State 0: LOW VOLATILITY / TREND (System HALT)")
    print("State 1: HIGH VOLATILITY / CHOP (Autoencoder KILL ZONE)")

print("\nRecent Market Memory Output:")
print(df[['time', 'close', 'hurst', 'regime_state']].tail(15).to_string(index=False))
