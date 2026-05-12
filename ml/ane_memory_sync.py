import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv
from rich.console import Console

console = Console()

MATRIX_FILE = "ANE_Deep_Matrix_10Yr.npy"
SYMBOL = "XAUUSD"

def update_ai_memory():
    console.print("\n[bold cyan][SYSTEM] Booting Live Memory Syncer...[/bold cyan]")
    
    if not os.path.exists(MATRIX_FILE):
        console.print(f"[bold red][CRITICAL] Base matrix {MATRIX_FILE} not found. Cannot append.[/bold red]")
        return

    # 1. Connect to MT5 to grab this week's data
    load_dotenv()
    if not mt5.initialize(path=os.getenv("MT5_PATH"), login=int(os.getenv("MT5_LOGIN")), password=os.getenv("MT5_PASSWORD"), server=os.getenv("MT5_SERVER")):
        console.print("[bold red][CRITICAL] MT5 Connection Failed. Memory sync aborted.[/bold red]")
        return

    console.print("[yellow]Extracting live market data from the past 7 days...[/yellow]")
    
    # Grab the last 10,000 minutes (roughly 1 week of active trading)
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 10000)
    mt5.shutdown()

    if rates is None or len(rates) == 0:
        console.print("[bold red][CRITICAL] Failed to retrieve live data.[/bold red]")
        return

    # 2. Process the new data
    df = pd.DataFrame(rates)
    df['ret'] = np.log(df['close'] / df['close'].shift(1))
    df['vol'] = df['ret'].rolling(60).std()
    df['hl_spread'] = df['high'] - df['low']
    
    sma_mean = df['close'].rolling(60).mean()
    sma_std = df['close'].rolling(60).std() + 1e-8
    df['sma_dist'] = (df['close'] - sma_mean) / sma_std
    
    df.dropna(inplace=True)
    new_features = df[['ret', 'vol', 'hl_spread', 'sma_dist']].values

    # 3. Append to the massive 10-Year Matrix
    console.print("[yellow]Fusing new memories with 10-Year historical matrix...[/yellow]")
    old_matrix = np.load(MATRIX_FILE)
    updated_matrix = np.vstack((old_matrix, new_features))
    
    # 4. Save the expanded brain
    np.save(MATRIX_FILE, updated_matrix)
    
    console.print(f"[bold green][SUCCESS] Matrix Updated! New Shape: {updated_matrix.shape}[/bold green]")
    console.print("[bold white]The AI has successfully absorbed this week's market behavior.[/bold white]\n")

if __name__ == "__main__":
    update_ai_memory()