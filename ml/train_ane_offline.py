import numpy as np
import os
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from rich.console import Console

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
console = Console()

# --- CONFIGURATION ---
# Pointing the engine to the new 10-year matrix
MATRIX_FILE = "ANE_Deep_Matrix_10Yr.npy"
MODEL_OUTPUT = "ANE_Liquidity_Hunter.keras"

def build_and_train_autoencoder(X_train):
    console.print("[yellow]Initializing Deep Autoencoder Architecture...[/yellow]")
    
    # The Institutional Brain: 4 inputs -> compress to 2 -> expand back to 4
    model = Sequential([
        Input(shape=(4,)),
        Dense(16, activation='relu'),
        Dropout(0.2),
        Dense(8, activation='relu'),
        Dense(2, activation='relu'),    # The Bottleneck (Where the magic happens)
        Dense(8, activation='relu'),
        Dense(16, activation='relu'),
        Dense(4, activation='linear')   # Reconstruction
    ])
    
    model.compile(optimizer='adam', loss='mse')
    
    # Early stopping prevents over-fitting to the past
    early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
    
    console.print("[yellow]Commencing 10-Year Neural Training Sequence...[/yellow]")
    console.print("[yellow](Processing 3 Million rows. Your CPU/GPU will spike. Stand by.)[/yellow]")
    
    model.fit(
        X_train, X_train,
        epochs=50,
        batch_size=512, # Increased batch size to handle the massive dataset faster
        shuffle=True,
        callbacks=[early_stop]
    )
    
    return model

def execute_offline_training():
    console.print("\n[bold cyan][SYSTEM] Initiating ANE Offline Training Sequence...[/bold cyan]")
    
    if not os.path.exists(MATRIX_FILE):
        console.print(f"[bold red][CRITICAL] Matrix file {MATRIX_FILE} not found.[/bold red]")
        return
        
    start_time = time.time()
    
    # 1. Load the pre-processed binary matrix instantly
    console.print(f"[green]Loading massive binary matrix: {MATRIX_FILE}...[/green]")
    training_data = np.load(MATRIX_FILE)
    console.print(f"Matrix shape confirmed: {training_data.shape}")
    
    # 2. Train the brain
    trained_model = build_and_train_autoencoder(training_data)
    
    # 3. Save the brain for the live V17 Pro bot to use
    trained_model.save(MODEL_OUTPUT)
    
    elapsed = time.time() - start_time
    console.print(f"\n[bold green][SUCCESS] {MODEL_OUTPUT} has been generated in {elapsed:.2f} seconds.[/bold green]")
    console.print("[bold white]The AI is fully calibrated with a decade of intelligence.[/bold white]\n")

if __name__ == "__main__":
    execute_offline_training()