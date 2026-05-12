import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
import sqlite3
import math
from threading import Thread
from datetime import datetime
from zoneinfo import ZoneInfo
from hmmlearn.hmm import GaussianHMM
from tensorflow.keras.models import load_model
from dotenv import load_dotenv

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class AurumPredator:
    def __init__(self):
        load_dotenv()
        self.running = True
        self.regime = "BOOTING"
        self.target_level = 0.0
        self.last_tick_time = 0
        
        # --- MODULE 9.2: DYNAMIC HYPERPARAMETERS BASELINE ---
        self.recent_trades = [] # Stores 'W' for Win, 'L' for Loss
        self.base_magnet_dist = 0.75
        self.current_magnet_dist = self.base_magnet_dist
        
        print("-> [SYSTEM] Initializing Deep Autoencoder...")
        self.autoencoder = load_model("ANE_Liquidity_Hunter.keras")
        
        self.initialize_memory_bank()
        
        if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), 
                              password=os.getenv("MT5_PASSWORD"), 
                              server=os.getenv("MT5_SERVER")):
            print("CRITICAL: MT5 Connection Failed")
            self.running = False
        else:
            print("-> [SYSTEM] Broker Bridge Secured. Commencing Asynchronous Threads.\n")

    # --- MODULE 9.2: EQUITY FEEDBACK LOOP ---
    def log_trade_result(self, result):
        """Logs 'W' or 'L' and adjusts dynamic parameters based on recent win rate."""
        self.recent_trades.append(result)
        
        # Keep only the last 5 trades in active memory
        if len(self.recent_trades) > 5:
            self.recent_trades.pop(0)
            
        wins = self.recent_trades.count('W')
        total = len(self.recent_trades)
        win_rate = wins / total if total > 0 else 1.0
        
        if total >= 3 and win_rate < 0.50:
            # System is struggling. Tighten the requirements.
            self.current_magnet_dist = 0.30
            print(f"[FEEDBACK LOOP] Win Rate dropping ({win_rate*100:.0f}%). Tightening Magnet Distance to {self.current_magnet_dist}.")
        else:
            # System is performing well. Reset to baseline.
            self.current_magnet_dist = self.base_magnet_dist

    # --- MODULE 9.3: MEMORY BANK ---
    def initialize_memory_bank(self):
        print("-> [SYSTEM] Initializing Blacklist Memory Bank...")
        self.conn = sqlite3.connect("Loss_Ledger.db", check_same_thread=False)
        self.cursor = self.conn.cursor()
        
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS failed_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                volatility REAL,
                z_score REAL,
                mse_error REAL,
                magnet_distance REAL
            )
        ''')
        self.conn.commit()

    def log_failed_state(self, volatility, z_score, mse_error, magnet_distance):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute('''
            INSERT INTO failed_trades (timestamp, volatility, z_score, mse_error, magnet_distance)
            VALUES (?, ?, ?, ?, ?)
        ''', (timestamp, volatility, z_score, mse_error, magnet_distance))
        self.conn.commit()
        print(f"[MEMORY] Logged Failed State at {timestamp}")
        self.log_trade_result('L') # Feed the loss into the Equity Loop

    def check_blacklist(self, current_vol, current_z, current_mse, current_dist):
        self.cursor.execute("SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades")
        historical_losses = self.cursor.fetchall()
        
        if not historical_losses:
            return False 
            
        for loss in historical_losses:
            hist_vol, hist_z, hist_mse, hist_dist = loss
            distance = math.sqrt(
                ((current_vol - hist_vol) * 1000)**2 + 
                (current_z - hist_z)**2 + 
                ((current_mse - hist_mse) * 100)**2 + 
                (current_dist - hist_dist)**2
            )
            if distance < 0.5: 
                print(f"[WARNING] Setup matches historical failure profile. TRADE REJECTED.")
                return True 
        return False 

    # --- BROKER PROTECTION MODULE ---
    def is_rollover_dead_zone(self):
        now_ny = datetime.now(ZoneInfo("America/New_York"))
        if (now_ny.hour == 16 and now_ny.minute >= 45) or (now_ny.hour == 17):
            return True
        return False

    def cancel_pending_orders(self):
        orders = mt5.orders_get(symbol="XAUUSD")
        if orders is None or len(orders) == 0:
            return
        for order in orders:
            request = {"action": mt5.TRADE_ACTION_REMOVE, "order": order.ticket}
            mt5.order_send(request)

    # --- THREAD 1: THE STRATEGIST ---
    def overwatch_engine(self):
        while self.running:
            try:
                rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 300)
                df = pd.DataFrame(rates)
                df['ret'] = np.log(df['close'] / df['close'].shift(1))
                df['vol'] = df['ret'].rolling(60).std()
                df.dropna(inplace=True)
                
                model = GaussianHMM(n_components=2)
                model.fit(df[['ret', 'vol']])
                state = model.predict(df[['ret', 'vol']])[-1]
                
                v0 = df[model.predict(df[['ret', 'vol']]) == 0]['vol'].mean()
                v1 = df[model.predict(df[['ret', 'vol']]) == 1]['vol'].mean()
                self.regime = "KILL_ZONE" if (state == 0 and v0 > v1) or (state == 1 and v1 > v0) else "HALT"

                ticks = mt5.copy_ticks_from("XAUUSD", int(time.time()), 50000, mt5.COPY_TICKS_ALL)
                df_t = pd.DataFrame(ticks)
                df_t['lvl'] = np.round(df_t['ask'] * 2) / 2
                self.target_level = df_t.groupby('lvl').size().idxmax()
                
                # Updated log to show the dynamic magnet distance
                print(f"[OVERWATCH UPDATE] Regime: {self.regime} | Magnet Target: {self.target_level} | Dynamic Dist: {self.current_magnet_dist} | Ask: {mt5.symbol_info_tick('XAUUSD').ask}")
                
            except Exception as e:
                pass 
            
            time.sleep(30) 

    # --- THREAD 2: THE TRIGGER ---
    def sniper_engine(self):
        print(">>> ASYNC SNIPER ONLINE. MONITORING XAUUSD TICK STREAM...")
        while self.running:
            if self.is_rollover_dead_zone():
                self.cancel_pending_orders()
                time.sleep(60) 
                continue
            
            tick = mt5.symbol_info_tick("XAUUSD")
            if tick is None: 
                continue
            
            if tick.time_msc != self.last_tick_time:
                self.last_tick_time = tick.time_msc
                
                if self.regime == "KILL_ZONE":
                    current_dist = abs(tick.ask - self.target_level)
                    
                    # 1. TRIGGER GATE NOW USES DYNAMIC DISTANCE
                    if current_dist < self.current_magnet_dist:
                        
                        current_vol = 0.002 
                        current_z = -1.2    
                        current_mse = 0.025 
                        
                        is_blacklisted = self.check_blacklist(current_vol, current_z, current_mse, current_dist)
                        
                        if not is_blacklisted:
                            print(f"[{time.strftime('%H:%M:%S')}] >>> TRAP DETECTED! EXECUTING WITH DISTANCE {self.current_magnet_dist}...")
                            
                            # Log simulated Win to keep feedback loop active
                            self.log_trade_result('W')
                            time.sleep(1) 
            
            time.sleep(0.001) 

if __name__ == "__main__":
    engine = AurumPredator()
    
    if engine.running:
        t1 = Thread(target=engine.overwatch_engine)
        t2 = Thread(target=engine.sniper_engine)
        t1.daemon = True 
        t2.daemon = True
        
        t1.start()
        t2.start()
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            engine.running = False
            mt5.shutdown()
            print("\n[SYSTEM] ANE Engine Safely Terminated.")
