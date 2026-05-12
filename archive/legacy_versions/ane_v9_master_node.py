import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
from dotenv import load_dotenv
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("=======================================================")
print("      AURUM NEURAL EDGE: MASTER CONTROL NODE ONLINE    ")
print("=======================================================\n")

load_dotenv()
if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), password=os.getenv("MT5_PASSWORD"), server=os.getenv("MT5_SERVER")):
    print("CRITICAL FAILURE: Live Broker Bridge Disconnected.")
    quit()

print("-> Broker Bridge: SECURE")
try:
    autoencoder = load_model("ANE_Liquidity_Hunter.keras")
    print("-> Neural Brain: LOADED AND ARMED\n")
except Exception as e:
    print(f"-> Brain Load Failed: {e}")
    quit()

def close_position(symbol, ticket, lot_size, order_type):
    price = mt5.symbol_info_tick(symbol).bid if order_type == mt5.ORDER_TYPE_SELL else mt5.symbol_info_tick(symbol).ask
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(lot_size),
        "type": order_type,
        "position": ticket,
        "price": price,
        "deviation": 10,
        "magic": 777777,
        "comment": "ANE_Stealth_Exit",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    mt5.order_send(request)

def execute_trap_hunter(symbol, current_ask, lot_size=0.01):
    print("\n[!!!] TRAP DETECTED. ENGAGING STEALTH SNIPER [!!!]")
    symbol_info = mt5.symbol_info(symbol)
    point = symbol_info.point
    
    # Dynamic Limit: Place order 300 points below current price to catch the drop
    limit_price = current_ask - (300 * point)
    hidden_sl = limit_price - (300 * point) # Risk 300 points
    hidden_tp = limit_price + (900 * point) # Target 900 points (1:3 Risk/Reward)
    
    print(f"-> Injecting Limit Order at: {limit_price:.2f}")
    print(f"-> Hidden SL: {hidden_sl:.2f} | Hidden TP: {hidden_tp:.2f}")
    
    request = {
        "action": mt5.TRADE_ACTION_PENDING,
        "symbol": symbol,
        "volume": float(lot_size),
        "type": mt5.ORDER_TYPE_BUY_LIMIT,
        "price": float(limit_price),
        "sl": 0.0, "tp": 0.0,
        "deviation": 10, "magic": 777777,
        "comment": "ANE_Trap_Hunter",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    
    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print("-> Sniper Missed. Order failed.")
        return False
        
    print("-> Ghost Order Injected. Monitoring Local Memory...\n")
    order_ticket = result.order
    position_filled = False
    
    while True:
        positions = mt5.positions_get(ticket=order_ticket)
        if positions is not None and len(positions) > 0:
            if not position_filled:
                print(f"[ALERT] LIMIT FILLED AT {limit_price:.2f}. WE ARE IN THE MARKET.")
                position_filled = True
            
            live_bid = mt5.symbol_info_tick(symbol).bid
            if live_bid <= hidden_sl:
                print(f"[RISK CONTROL] Hidden SL Hit ({live_bid:.2f}). Liquidating.")
                close_position(symbol, order_ticket, lot_size, mt5.ORDER_TYPE_SELL)
                return True
            elif live_bid >= hidden_tp:
                print(f"[PROFIT LOCK] Hidden TP Hit ({live_bid:.2f}). Securing Capital.")
                close_position(symbol, order_ticket, lot_size, mt5.ORDER_TYPE_SELL)
                return True
        time.sleep(1)

# The Autonomous Loop
print("Initiating Continuous AI Radar... (Press Ctrl+C to terminate)")
try:
    while True:
        gold_raw = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 120)
        silver_raw = mt5.copy_rates_from_pos("XAGUSD", mt5.TIMEFRAME_M1, 0, 120)
        if gold_raw is None or silver_raw is None:
            time.sleep(10)
            continue

        df = pd.merge(pd.DataFrame(gold_raw)[['time', 'close']], pd.DataFrame(silver_raw)[['time', 'close']], on='time')
        df['ratio'] = df['close_x'] / df['close_y']
        df['mean'] = df['ratio'].rolling(120, min_periods=1).mean()
        df['std'] = df['ratio'].rolling(120, min_periods=1).std().replace(0, 0.0001)
        df['z_score'] = (df['ratio'] - df['mean']) / df['std']
        
        live_data = df.iloc[-1:]
        scaler = MinMaxScaler()
        scaler.fit(df[['close_x', 'close_y', 'z_score']])
        live_scaled = scaler.transform(live_data[['close_x', 'close_y', 'z_score']])
        
        reconstruction = autoencoder.predict(live_scaled, verbose=0)
        mse = np.mean(np.power(live_scaled - reconstruction, 2), axis=1)[0]
        
        gold_ask = mt5.symbol_info_tick("XAUUSD").ask
        print(f"[{pd.to_datetime(live_data['time'].values[0], unit='s')}] XAUUSD: {gold_ask:.2f} | AI Error: {mse:.5f}")
        
        # The AI Trigger Threshold
        if mse > 0.024:
            # The AI takes control and halts the radar to manage the trade
            trade_completed = execute_trap_hunter("XAUUSD", gold_ask)
            if trade_completed:
                print("\n-> Trade Concluded. Resuming AI Radar...\n")
        
        time.sleep(60)

except KeyboardInterrupt:
    print("\n--- MASTER NODE TERMINATED ---")
    mt5.shutdown()
