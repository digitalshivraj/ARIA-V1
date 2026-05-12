import MetaTrader5 as mt5
import pandas as pd
import os
from dotenv import load_dotenv
import time

# --- ANE TIER-1 MASS EXTRACTION MATRIX ---
print("Initializing ANE Data Harvester (Bypassing Cold Cache)...")

load_dotenv()
login = int(os.getenv("MT5_LOGIN"))
password = os.getenv("MT5_PASSWORD")
server = os.getenv("MT5_SERVER")

if not mt5.initialize(login=login, password=password, server=server):
    print("Connection failed, error code =", mt5.last_error())
    quit()

print("Connection Successful. Penetrating MT5 Throttle...")

# The Target Assets
symbols = ["XAUUSD", "XAGUSD", "USDJPY"]
timeframe = mt5.TIMEFRAME_M1
num_candles = 50000 # Reduced to 50,000 to warm up the MT5 cache

for symbol in symbols:
    print(f"--> Waking up {symbol} on broker servers...")
    
    # 1. Force MT5 to physically subscribe to the data feed
    if not mt5.symbol_select(symbol, True):
        print(f"    [!] Failed to select {symbol}. Check exact symbol name.")
        continue
        
    # 2. Give MT5 a 2-second breather to fetch the history from IC Markets
    time.sleep(2)
    
    print(f"--> Requesting {num_candles} candles for {symbol}...")
    start_time = time.time()
    
    # Extract the data
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, num_candles)
    
    if rates is None or len(rates) == 0:
        # If it fails, print the exact internal MT5 error code so we can decrypt it
        print(f"    [!] Failed to download data for {symbol}. MT5 Error Code: {mt5.last_error()}")
    else:
        # Convert and Save
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s') 
        filename = f"{symbol}_M1_Tier1_Data.csv"
        df.to_csv(filename, index=False)
        
        elapsed = round(time.time() - start_time, 2)
        print(f"    [SUCCESS] Saved {len(df)} rows to {filename} in {elapsed} seconds.")

mt5.shutdown()
print("--- ALL EXTRACTIONS COMPLETE. PIPELINE CLOSED. ---")
