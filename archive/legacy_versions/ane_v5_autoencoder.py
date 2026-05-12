import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# Suppress minor TensorFlow CPU warnings for a clean console
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Initializing ANE Deep Autoencoder Matrix...")

# 1. Load the Mathematical Matrix
try:
    df = pd.read_csv("ANE_Master_Matrix.csv")
except FileNotFoundError:
    print("[!] Error: ANE_Master_Matrix.csv not found. Run Phase 2 first.")
    quit()

print("Loading Data into the Neural Forge...")
# We feed the AI the raw price action AND our calculated Z-Scores
features = df[['close_gold', 'close_silver', 'z_score']].values

# 2. Institutional Data Scaling
# Neural networks require data to be scaled between 0 and 1 to learn efficiently
scaler = MinMaxScaler()
scaled_features = scaler.fit_transform(features)

# 3. Architecting the Neural Network
print("Constructing the Autoencoder Architecture...")
input_dim = scaled_features.shape[1]

# Input Layer
input_layer = Input(shape=(input_dim,))

# The Encoder (Compressing the market into the "Latent Space")
encoded = Dense(16, activation='relu')(input_layer)
latent_space = Dense(4, activation='relu')(encoded) # The Bottleneck

# The Decoder (Attempting to rebuild the market data)
decoded = Dense(16, activation='relu')(latent_space)
output_layer = Dense(input_dim, activation='linear')(decoded)

# Compile the Brain
autoencoder = Model(inputs=input_layer, outputs=output_layer)
autoencoder.compile(optimizer='adam', loss='mse')

# 4. Training the AI
print("\nInitiating Deep Learning Sequence... (Please wait)")
# We use 10 epochs (training cycles) and test it against 10% of unseen data (validation_split)
history = autoencoder.fit(
    scaled_features, 
    scaled_features, 
    epochs=10, 
    batch_size=256, 
    validation_split=0.1, 
    verbose=1
)

print("\n--- NEURAL TRAINING COMPLETE ---")

# 5. Save the Brain
autoencoder.save("ANE_Liquidity_Hunter.keras")
print("[SUCCESS] Brain saved as: ANE_Liquidity_Hunter.keras")
print("[SUCCESS] The AI is fully trained and armed.")
