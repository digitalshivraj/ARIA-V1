import MetaTrader5 as mt5
import time
import os
from dotenv import load_dotenv

print("Initializing ANE Stealth Execution Matrix...")

# 1. Establish Secure Live Bridge
load_dotenv()
if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), password=os.getenv("MT5_PASSWORD"), server=os.getenv("MT5_SERVER")):
    print("CRITICAL FAILURE: Could not connect to Broker.")
    quit()

print("Broker Bridge Secure. Arming Ghost Protocols...\n")

def inject_stealth_limit_buy(symbol, lot_size, drop_points, sl_points, tp_points):
    """
    Injects a Buy Limit order below current price to catch the 'Liquidity Vacuum' trap,
    and manages the SL/TP entirely in local Python memory.
    """
    symbol_info = mt5.symbol_info(symbol)
    if symbol_info is None:
        print(f"[!] Symbol {symbol} not found.")
        return

    # Calculate the precise Limit Order price (e.g., 200 points below current asking price)
    current_ask = mt5.symbol_info_tick(symbol).ask
    point = symbol_info.point
    limit_price = current_ask - (drop_points * point)
    
    # Calculate our HIDDEN Stop Loss and Take Profit
    hidden_sl = limit_price - (sl_points * point)
    hidden_tp = limit_price + (tp_points * point)
    
    print("==========================================================")
    print(f" TARGET DETECTED: {symbol}")
    print(f" Current Ask Price : {current_ask}")
    print(f" Injecting Limit Order at: {limit_price}")
    print(f" [LOCAL MEMORY] Hidden SL: {hidden_sl} | Hidden TP: {hidden_tp}")
    print("==========================================================\n")

    # The Ghost Order Request (Notice sl=0.0 and tp=0.0)
    request = {
        "action": mt5.TRADE_ACTION_PENDING,
        "symbol": symbol,
        "volume": float(lot_size),
        "type": mt5.ORDER_TYPE_BUY_LIMIT,
        "price": float(limit_price),
        "sl": 0.0,  # Hidden from Broker
        "tp": 0.0,  # Hidden from Broker
        "deviation": 10,
        "magic": 777777, # ANE's unique tracking signature
        "comment": "ANE_Stealth_Injection",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    # Send the order to the broker
    result = mt5.order_send(request)
    
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"Execution Failed. MT5 Error Code: {result.retcode}")
        return
        
    print("[SUCCESS] Ghost Order Injected. Broker is blind to our exit strategy.")
    order_ticket = result.order
    
    # The Local Memory Management Loop
    print("\nInitiating Local Tick Monitoring. Waiting for Limit Order to Fill...")
    
    position_filled = False
    
    try:
        while True:
            # Check if the pending order became an active position
            positions = mt5.positions_get(ticket=order_ticket)
            
            if positions is not None and len(positions) > 0:
                if not position_filled:
                    print(f"\n[ALERT] TRAP TRIGGERED. LIMIT ORDER FILLED AT {limit_price}!")
                    print("Engaging Stealth Defense Grid (Local SL/TP Monitoring)...")
                    position_filled = True
                
                # Monitor the live price against our hidden variables
                live_bid = mt5.symbol_info_tick(symbol).bid
                
                if live_bid <= hidden_sl:
                    print(f"\n[RISK CONTROL] Hidden SL Hit at {live_bid}. Liquidating Position.")
                    close_position(symbol, order_ticket, lot_size, mt5.ORDER_TYPE_SELL)
                    break
                
                elif live_bid >= hidden_tp:
                    print(f"\n[PROFIT LOCK] Hidden TP Hit at {live_bid}. Securing Capital.")
                    close_position(symbol, order_ticket, lot_size, mt5.ORDER_TYPE_SELL)
                    break
            
            # Sleep briefly to avoid overloading the CPU while waiting
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n[MANUAL OVERRIDE] Terminating Stealth Matrix.")

def close_position(symbol, ticket, lot_size, order_type):
    # Sends a raw closing command to exit the market instantly
    price = mt5.symbol_info_tick(symbol).bid
    close_request = {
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
    result = mt5.order_send(close_request)
    if result.retcode == mt5.TRADE_RETCODE_DONE:
        print("-> Position successfully closed and wiped from broker server.")
    else:
        print(f"-> Exit Error. Code: {result.retcode}")

# --- EXECUTION COMMAND ---
# We are telling ANE to place a 0.01 lot Buy Limit order 500 points ($5.00) below current price.
# It will keep a hidden SL of 300 points ($3.00) and a hidden TP of 1000 points ($10.00).
inject_stealth_limit_buy(symbol="XAUUSD", lot_size=0.01, drop_points=500, sl_points=300, tp_points=1000)

mt5.shutdown()
