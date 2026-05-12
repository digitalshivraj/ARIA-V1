import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# Suppress minor CPU warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Initializing ANE Institutional Trap Scanner...")

# 1. Load the Data Matrix
try:
    df = pd.read_csv("ANE_Master_Matrix.csv")
except FileNotFoundError:
    print("[!] Error: Matrix not found.")
    quit()

# 2. Scale the Data
features = df[['close_gold', 'close_silver', 'z_score']].values
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)

# 3. Load the Trained AI Brain
print("Loading Neural Brain (ANE_Liquidity_Hunter.keras)...")
autoencoder = load_model("ANE_Liquidity_Hunter.keras")

# 4. Scan the Matrix (Now optimized for IDLE)
print("Scanning 50,000 minutes of market history for Liquidity Vacuums...")
print("Executing silent batch processing. Please wait 1 to 2 minutes. Do not click the window...")

# We added batch_size=512 to chunk the memory, and verbose=0 to turn off the animation that crashes IDLE
reconstructions = autoencoder.predict(scaled_features, batch_size=512, verbose=0)

# Calculate the Reconstruction Error
mse = np.mean(np.power(scaled_features - reconstructions, 2), axis=1)
df['reconstruction_error'] = mse

# 5. Isolate the Traps
threshold = np.percentile(mse, 99.5)
anomalies = df[df['reconstruction_error'] > threshold]

print("\n--- TRAP SCANNER COMPLETE ---")
print(f"[ALERT] Found {len(anomalies)} severe Liquidity Vacuum events.")
print("\nTop 15 Most Violent Institutional Traps detected in this dataset:")
print("(These are the exact minutes where retail traders were slaughtered and ANE will buy the reversal)\n")

# Display the most violent traps
top_traps = anomalies.sort_values(by='reconstruction_error', ascending=False).head(15)
print(top_traps[['time', 'close_gold', 'z_score', 'reconstruction_error']].to_string(index=False))
