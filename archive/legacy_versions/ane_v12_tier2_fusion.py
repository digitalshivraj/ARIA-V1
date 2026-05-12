import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
from hmmlearn.hmm import GaussianHMM
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from dotenv import load_dotenv

print("=======================================================")
print("      AURUM NEURAL EDGE: TIER-2 FUSION (DRY RUN)       ")
print("=======================================================\n")

load_dotenv()
mt5.initialize(login=int(os.getenv("MT5_LOGIN")), password=os.getenv("MT5_PASSWORD"), server=os.getenv("MT5_SERVER"))

# 1. LOAD THE BRAIN (Tier-1)
autoencoder = load_model("ANE_Liquidity_Hunter.keras")

# 2. DEFINE THE REGIME FILTER (HMM)
def get_regime():
    # Pulling M1 data for HMM
    rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 500)
    df = pd.DataFrame(rates)
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['volatility'] = df['log_return'].rolling(window=60).std()
    df.dropna(inplace=True)
    
    # Simple HMM Check
    model = GaussianHMM(n_components=2, covariance_type="full")
    model.fit(df[['log_return', 'volatility']])
    current_state = model.predict(df[['log_return', 'volatility']])[-1]
    
    # Decrypt: Is it high or low volatility?
    v0 = df[model.predict(df[['log_return', 'volatility']]) == 0]['volatility'].mean()
    v1 = df[model.predict(df[['log_return', 'volatility']]) == 1]['volatility'].mean()
    
    kill_zone_state = 0 if v0 > v1 else 1
    return "KILL_ZONE" if current_state == kill_zone_state else "HALT"

# 3. DEFINE THE LIQUIDITY SCANNER
def get_liquidity_target():
    ticks = mt5.copy_ticks_from("XAUUSD", int(time.time()), 50000, mt5.COPY_TICKS_ALL)
    df = pd.DataFrame(ticks)
    df['price_level'] = np.round(df['ask'] * 2) / 2
    vol_profile = df.groupby('price_level').size().reset_index(name='vol')
    target_level = vol_profile.sort_values(by='vol', ascending=False).iloc[0]['price_level']
    return target_level

# --- MAIN FUSION LOOP ---
try:
    while True:
        # A. REGIME CHECK
        regime = get_regime()
        
        # B. RADAR CHECK (Autoencoder)
        gold_raw = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 120)
        silver_raw = mt5.copy_rates_from_pos("XAGUSD", mt5.TIMEFRAME_M1, 0, 120)
        # (Simplified scaling for the dry run)
        g_c = gold_raw[-1]['close']
        s_c = silver_raw[-1]['close']
        z = ( (g_c/s_c) - (np.mean([x['close'] for x in gold_raw])/np.mean([x['close'] for x in silver_raw])) ) # Dummy Z for loop
        
        # C. LIQUIDITY TARGET
        target = get_liquidity_target()
        current_ask = mt5.symbol_info_tick("XAUUSD").ask
        
        # PRINT STATUS
        print(f"[{time.strftime('%H:%M:%S')}] Regime: {regime} | Target: {target} | Ask: {current_ask:.2f}")
        
        # LOGIC: If Regime is Kill Zone AND Price is near Target, the Radar becomes hypersensitive
        if regime == "KILL_ZONE" and abs(current_ask - target) < 1.0:
            print(">>> CRITICAL SIGNAL: AI DETECTED LIQUIDITY SWEEP. VERIFYING REVERSAL...")
            # Here we would call the Sniper
            
        time.sleep(60)

except KeyboardInterrupt:
    print("\n--- DRY RUN TERMINATED ---")
    mt5.shutdown()
