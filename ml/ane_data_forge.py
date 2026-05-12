import pandas as pd
import numpy as np
import time
import os
from rich.console import Console

console = Console()

# --- CONFIGURATION ---
CSV_FILE = "XAUUSD_2018_2026_M1.csv"
OUTPUT_MATRIX = "ANE_Deep_Matrix_10Yr.npy"

def forge_institutional_data():
    console.print(f"\n[bold cyan][SYSTEM] Initiating 10-Year Data Forge...[/bold cyan]")
    
    if not os.path.exists(CSV_FILE):
        console.print(f"[bold red][CRITICAL] {CSV_FILE} not found in the Aurum_Neural_Edge folder![/bold red]")
        return

    start_time = time.time()
    
    console.print(f"[yellow]Ingesting 10 years of pristine historical data from {CSV_FILE}...[/yellow]")
    console.print("[yellow](This may take a moment. Do not close the window.)[/yellow]")
    
    try:
        df = pd.read_csv(CSV_FILE)
        df.columns = [col.lower().replace(' ', '_') for col in df.columns]
    except Exception as e:
        console.print(f"[bold red][CRITICAL] Pandas failed to read CSV: {e}[/bold red]")
        return

    original_len = len(df)
    console.print(f"[green]Successfully loaded {original_len:,} rows of market data.[/green]")

    console.print("[yellow]Calculating kinetic features (Volatility, Momentum, Spread)...[/yellow]")
    
    # --- SAFER MATH CALCULATION (Prevents SyntaxErrors) ---
    df['ret'] = np.log(df['close'] / df['close'].shift(1))
    df['vol'] = df['ret'].rolling(60).std()
    df['hl_spread'] = df['high'] - df['low']
    
    sma_mean = df['close'].rolling(60).mean()
    sma_std = df['close'].rolling(60).std() + 1e-8
    df['sma_dist'] = (df['close'] - sma_mean) / sma_std
    # ------------------------------------------------------
    
    df.dropna(inplace=True)
    
    features = df[['ret', 'vol', 'hl_spread', 'sma_dist']].values
    
    console.print(f"[yellow]Compressing multi-million row array to {OUTPUT_MATRIX}...[/yellow]")
    np.save(OUTPUT_MATRIX, features)
    
    elapsed = time.time() - start_time
    console.print(f"\n[bold green][SUCCESS] 10-Year Data Forge Complete in {elapsed:.2f} seconds![/bold green]")
    console.print(f"[bold white]Final Training Matrix Shape:[/bold white] [bold cyan]{features.shape}[/bold cyan]")
    console.print("[bold white]The AI has successfully mapped a decade of Gold history.[/bold white]\n")

if __name__ == "__main__":
    forge_institutional_data()