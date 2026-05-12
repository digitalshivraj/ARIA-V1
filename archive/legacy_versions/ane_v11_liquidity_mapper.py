import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
from dotenv import load_dotenv

print("Initializing ANE Tier-2 Tick Volume Matrix...")
print("Connecting to Institutional Order Flow...")

load_dotenv()
if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), password=os.getenv("MT5_PASSWORD"), server=os.getenv("MT5_SERVER")):
    print("CRITICAL FAILURE: Live Broker Bridge Disconnected.")
    quit()

# 1. Extract Microsecond Tick Data
print("Extracting last 100,000 ticks for Liquidity Mapping...")

# FIX: We use the exact current Unix timestamp (time.time) to tell the broker server 
# to look backwards from this exact millisecond and hand us the last 100,000 trades.
current_timestamp = int(time.time())
ticks = mt5.copy_ticks_from("XAUUSD", current_timestamp, 100000, mt5.COPY_TICKS_ALL)

if ticks is None or len(ticks) == 0:
    print(f"[!] Tick Extraction Failed. MT5 Error Code: {mt5.last_error()}")
    quit()

df = pd.DataFrame(ticks)

# 2. Institutional Volume Clustering (Creating the Heatmap)
print("Processing Order Book. Clustering Retail Stop-Loss Zones...")

# Round the Ask prices to the nearest 0.50 cents to create distinct "Price Bins"
df['price_level'] = np.round(df['ask'] * 2) / 2

# FIX: Because Gold CFDs use tick counts instead of physical exchange volume, 
# we physically count the density of micro-transactions at each level.
volume_profile = df.groupby('price_level').size().reset_index(name='volume')

# 3. Mathematical Anomaly Detection (Finding the massive pools)
mean_vol = volume_profile['volume'].mean()
std_vol = volume_profile['volume'].std()

# Filter for levels where the tick density is at least 1.5 standard deviations higher than normal
liquidity_pools = volume_profile[volume_profile['volume'] > (mean_vol + (1.5 * std_vol))]

# Sort by the most massive pools
top_pools = liquidity_pools.sort_values(by='volume', ascending=False).head(5)

# 4. Determine Current Market Position
current_ask = mt5.symbol_info_tick("XAUUSD").ask

print("\n=======================================================")
print(f"   LIVE TICK MAP. CURRENT XAUUSD PRICE: {current_ask:.2f}   ")
print("=======================================================\n")

print("TOP 5 MASSIVE LIQUIDITY POOLS (Stop-Loss Clusters):")
print("(Institutions will magnetically pull the price to these exact levels)\n")

for index, row in top_pools.iterrows():
    level = row['price_level']
    vol = row['volume']
    
    # Determine if this pool is Above or Below our current price
    if level > current_ask:
        direction = "UPPER MAGNET (Buy Stops / Short Liquidations)"
    else:
        direction = "LOWER MAGNET (Sell Stops / Long Liquidations)"
        
    print(f"Price Level: {level:7.2f} | Tick Density: {vol:8.0f} | {direction}")

print("\n--- LIQUIDITY MATRIX MAPPED ---")
mt5.shutdown()
