import pandas as pd
import numpy as np

print("Initializing ANE Tier-1 Statistical Engine...")
print("Loading Multi-Asset Data Matrix...")

# 1. Load the raw fuel we just extracted
try:
    gold = pd.read_csv("XAUUSD_M1_Tier1_Data.csv")
    silver = pd.read_csv("XAGUSD_M1_Tier1_Data.csv")
except FileNotFoundError:
    print("[!] Error: Data files not found. Ensure you are running this from the Aurum_Neural_Edge folder.")
    quit()

# 2. Align the timelines perfectly
gold['time'] = pd.to_datetime(gold['time'])
silver['time'] = pd.to_datetime(silver['time'])

# Merge the dataframes so every minute of Gold perfectly matches the exact same minute of Silver
print("Triangulating Gold and Silver Timelines...")
df = pd.merge(gold[['time', 'close']], silver[['time', 'close']], on='time', suffixes=('_gold', '_silver'))

# 3. The Core Mathematics: The Cointegration Z-Score
print("Calculating Institutional Z-Scores (The Rubber Band Matrix)...")

# Calculate the Gold/Silver Ratio
df['gold_silver_ratio'] = df['close_gold'] / df['close_silver']

# Calculate the Rolling Z-Score (Using a 2-hour / 120-minute rolling window for intraday snaps)
window = 120
df['ratio_mean'] = df['gold_silver_ratio'].rolling(window=window).mean()
df['ratio_std'] = df['gold_silver_ratio'].rolling(window=window).std()

# The Z-Score Formula: (Current Ratio - Average Ratio) / Standard Deviation
df['z_score'] = (df['gold_silver_ratio'] - df['ratio_mean']) / df['ratio_std']

# Clean up the empty rows from the start of the rolling calculation
df = df.dropna()

print("\n--- MATHEMATICAL ENGINE COMPLETE ---")
print("Here are the most recent market minutes and their hidden Z-Scores:")
print("(Look for Z-Scores above 2.5 or below -2.5. Those are the trap zones.)\n")

# Display the last 15 minutes of the matrix
print(df[['time', 'close_gold', 'close_silver', 'z_score']].tail(15).to_string(index=False))

# Save this highly processed data for the AI to learn from later
df.to_csv("ANE_Master_Matrix.csv", index=False)
print("\n[SUCCESS] Master Matrix saved. Ready for Deep Autoencoder Training.")
