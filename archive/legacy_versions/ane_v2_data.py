import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import os

print("Initializing Aurum Neural Edge - Institutional Quant Pipeline V2...")

if not mt5.initialize():
    print("MT5 Connection failed!")
    quit()

symbol = "XAUUSD"
num_candles = 50000 # Downloading a massive historical dataset

print(f"Downloading {num_candles} M1 candles for {symbol}...")
rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, num_candles)

if rates is not None:
    df = pd.DataFrame(rates)
    df['time'] = pd.to_datetime(df['time'], unit='s')
    
    print("Calculating Institutional Features. Please wait...")
    
    # 1. TIME DIMENSION (Session & News Awareness)
    df['hour'] = df['time'].dt.hour
    df['minute'] = df['time'].dt.minute
    
    # 2. STRUCTURAL DIMENSION (Trend)
    df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    # 3. MOMENTUM DIMENSION (Your MACD Divergence Logic)
    ema_12 = df['close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD_line'] = ema_12 - ema_26
    df['MACD_signal'] = df['MACD_line'].ewm(span=9, adjust=False).mean()
    df['MACD_hist'] = df['MACD_line'] - df['MACD_signal']
    
    # 4. VOLATILITY DIMENSION (ATR Proxy for Institutional Chaos)
    df['spread'] = df['high'] - df['low']
    df['ATR_14'] = df['spread'].rolling(window=14).mean()
    
    # 5. ORDER FLOW DIMENSION (Tick Volume Anomaly)
    df['vol_avg_20'] = df['tick_volume'].rolling(window=20).mean()
    # Adding a tiny number (0.001) to prevent dividing by zero errors
    df['volume_anomaly'] = df['tick_volume'] / (df['vol_avg_20'] + 0.001) 
    
    # 6. PRICE ACTION DIMENSION (Mathematical Candlestick Patterns)
    df['body_size'] = abs(df['close'] - df['open'])
    # Calculate wicks to teach the AI about rejection and sweeps
    df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
    df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
    
    # 7. SMART MONEY DIMENSION (ICT Fair Value Gaps)
    # FVG Bullish: Low of candle 3 is higher than High of candle 1
    df['fvg_bullish'] = np.where(df['low'] > df['high'].shift(2), df['low'] - df['high'].shift(2), 0)
    # FVG Bearish: High of candle 3 is lower than Low of candle 1
    df['fvg_bearish'] = np.where(df['high'] < df['low'].shift(2), df['low'].shift(2) - df['high'], 0)
    
    print("Cleaning dataset...")
    # Drop the first 50 rows because rolling averages (like EMA 50) need time to calculate
    df.dropna(inplace=True)
    
    # Save the V2 Dataset
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, "XAUUSD_V2_Training_Data.csv")
    df.to_csv(file_path, index=False)
    
    print(f"\n--- SUCCESS! V2 INSTITUTIONAL DATASET SAVED ---")
    print(f"Total Rows Saved: {len(df)}")
    print(f"File Location: {file_path}")
    print("The AI now has access to Time, Volatility, Divergence, Order Flow, and SMC Concepts!")

else:
    print("ERROR: Failed to download data.")

mt5.shutdown()
