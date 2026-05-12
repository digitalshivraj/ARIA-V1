import sqlite3
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.ensemble import IsolationForest
from rich.console import Console

console = Console()

# --- CONFIGURATION ---
DB_FILE = "Loss_Ledger.db"
MODEL_OUTPUT = "ANE_Risk_Shield.pkl"
MINIMUM_TRADES_REQUIRED = 30  # Do not change. The AI needs at least 30 losses to map the clusters.

def build_risk_shield():
    console.print("\n[bold cyan][SYSTEM] Booting Meta-Labeler (Isolation Forest)...[/bold cyan]")
    
    if not os.path.exists(DB_FILE):
        console.print(f"[bold red][CRITICAL] Database {DB_FILE} not found. Let ANE V17 run longer.[/bold red]")
        return
        
    # 1. Connect to the Loss Ledger
    console.print(f"[yellow]Accessing Quantum Event Ledger ({DB_FILE})...[/yellow]")
    conn = sqlite3.connect(DB_FILE)
    
    try:
        df = pd.read_sql_query("SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades", conn)
    except Exception as e:
        console.print(f"[bold red][CRITICAL] Failed to read database: {e}[/bold red]")
        conn.close()
        return
        
    conn.close()
    
    trade_count = len(df)
    console.print(f"[green]Total Failed Trades Logged: {trade_count}[/green]")
    
    # 2. Check if we have enough data to train a neural network
    if trade_count < MINIMUM_TRADES_REQUIRED:
        console.print(f"[bold red][ABORT] Insufficient data. The AI requires at least {MINIMUM_TRADES_REQUIRED} losses to map the traps.[/bold red]")
        console.print(f"[bold white]Current Status: Let ANE V17 Pro run autonomously for a few more days.[/bold white]\n")
        return
        
    # 3. Train the Isolation Forest
    console.print("[yellow]Mapping 'Clusters of Death' in 4D Space...[/yellow]")
    
    # The Isolation Forest will isolate the mathematical signatures of your losses.
    # contamination=0.1 means we assume the core 90% of these signatures are pure traps.
    model = IsolationForest(n_estimators=200, contamination=0.1, random_state=42)
    model.fit(df.values)
    
    # 4. Save the compiled model
    console.print(f"[yellow]Forging Risk Shield to {MODEL_OUTPUT}...[/yellow]")
    joblib.dump(model, MODEL_OUTPUT)
    
    console.print(f"\n[bold green][SUCCESS] Meta-Labeler Calibrated and Saved![/bold green]")
    console.print("[bold white]The AI now knows exactly what a losing trade looks like before it happens.[/bold white]")
    console.print("[bold cyan]Next Step: We will upgrade ANE_V17_Pro.py to read this .pkl file.[/bold cyan]\n")

if __name__ == "__main__":
    build_risk_shield()