import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
from dotenv import load_dotenv
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# Suppress minor CPU warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Initializing ANE Live Radar Node...")

# 1. Establish Secure Live Bridge
load_dotenv()
if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), password=os.getenv("MT5_PASSWORD"), server=os.getenv("MT5_SERVER")):
    print("CRITICAL FAILURE: Could not connect to Live Broker.")
    quit()

# 2. Load the Neural Brain
print("Accessing Neural Memory (ANE_Liquidity_Hunter.keras)...")
try:
    autoencoder = load_model("ANE_Liquidity_Hunter.keras")
except Exception as e:
    print(f"[!] Brain load failed. Check file. Error: {e}")
    quit()

print("\n=======================================================")
print("   RADAR ONLINE. SCANNING LIVE MARKET EVERY 60 SECONDS   ")
print("   To terminate the radar manually, press Ctrl + C       ")
print("=======================================================\n")

# 3. The Live Execution Loop
try:
    while True:
        # Request the most recent 120 minutes to calculate the current Z-Score
        gold_raw = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 120)
        silver_raw = mt5.copy_rates_from_pos("XAGUSD", mt5.TIMEFRAME_M1, 0, 120)
        
        if gold_raw is None or silver_raw is None:
            print("[!] Connection blip. Waiting 10 seconds...")
            time.sleep(10)
            continue

        gold = pd.DataFrame(gold_raw)
        silver = pd.DataFrame(silver_raw)

        # Triangulate and Calculate Math
        df = pd.merge(gold[['time', 'close']], silver[['time', 'close']], on='time', suffixes=('_gold', '_silver'))
        df['ratio'] = df['close_gold'] / df['close_silver']
        df['mean'] = df['ratio'].rolling(120, min_periods=1).mean()
        
        # Prevent division by zero if standard deviation is completely flat
        df['std'] = df['ratio'].rolling(120, min_periods=1).std().replace(0, 0.0001) 
        df['z_score'] = (df['ratio'] - df['mean']) / df['std']
        
        # Isolate the exact current minute
        live_data = df.iloc[-1:]
        
        # Scale the data dynamically for the AI using the 2-hour window
        scaler = MinMaxScaler()
        scaler.fit(df[['close_gold', 'close_silver', 'z_score']])
        live_scaled = scaler.transform(live_data[['close_gold', 'close_silver', 'z_score']])
        
        # Feed the current minute to the AI
        reconstruction = autoencoder.predict(live_scaled, verbose=0)
        mse = np.mean(np.power(live_scaled - reconstruction, 2), axis=1)[0]
        
        # Extract variables for the console output
        current_time = pd.to_datetime(live_data['time'].values[0], unit='s')
        gold_price = live_data['close_gold'].values[0]
        live_z = live_data['z_score'].values[0]
        
        # The AI Alert Logic based on our Phase 4 scanner data
        alert_tag = ""
        if mse > 0.024:
            alert_tag = " <<< EXTREME TRAP IMMINENT. DO NOT ENTER! >>>"
        elif mse > 0.015:
            alert_tag = " << WARNING: LIQUIDITY ANOMALY FORMING >>"
            
        # Broadcast to Terminal
        print(f"[{current_time}] XAUUSD: {gold_price:.2f} | Z-Score: {live_z:5.2f} | AI Error: {mse:.5f}{alert_tag}")
        
        # Sleep for 60 seconds until the next 1-minute candle prints
        time.sleep(60)

except KeyboardInterrupt:
    print("\n--- RADAR MANUALLY TERMINATED BY PRINCIPAL ---")
    mt5.shutdown()
