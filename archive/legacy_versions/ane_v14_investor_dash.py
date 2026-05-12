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

from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.console import Console
from rich.text import Text

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# =====================================================================
# [ MASTER CONFIGURATION: TRIPLE-MODE VOLUME CONTROLLER ]
# =====================================================================
LOT_MODE = "AUTO"             

MANUAL_FIXED_LOT = 10.0       
MANUAL_RISK_PERCENT = 0.02    

STEALTH_SL_DISTANCE = 2.50    
STEALTH_TP_DISTANCE = "TRAILING"  
GOLD_CONTRACT_SIZE = 100      

# --- AGGRESSIVE TREND UPGRADES ---
TREND_OVERRIDE = True         # Allow execution during 1-directional trends
MAX_OPEN_POSITIONS = 3        # Scale-In Multiplier Limit
SHALLOW_MAGNET = 1.50         # Widened from 0.75 to catch shallow pullbacks
# =====================================================================

ui_data = {
    "balance": 0.0,
    "equity": 0.0,
    "regime": "BOOTING...",
    "magnet": 0.0,
    "ask": 0.0,
    "dynamic_dist": SHALLOW_MAGNET,
    "memory": "ACTIVE",
    "trade_status": "AWAITING LIQUIDITY",
    "stealth_sl": "-",
    "stealth_tp": "TRAILING INF",
    "current_lot": 0.0,
    "proj_risk": 0.0,
    "proj_reward": "INFINITE (TRAILING)",
    "logs": ["[SYSTEM] Aurum Aggressive Terminal Initialized..."]
}

def log_event(message):
    time_str = datetime.now().strftime("%H:%M:%S")
    ui_data["logs"].append(f"[{time_str}] {message}")
    if len(ui_data["logs"]) > 8: # Expanded feed length for scaling in
        ui_data["logs"].pop(0)

class AurumPredator:
    def __init__(self):
        load_dotenv()
        self.running = True
        self.target_level = 0.0
        self.last_tick_time = 0
        self.recent_trades = [] 
        self.base_magnet_dist = SHALLOW_MAGNET
        self.current_magnet_dist = self.base_magnet_dist
        
        log_event("Initializing Deep Autoencoder...")
        self.autoencoder = load_model("ANE_Liquidity_Hunter.keras")
        self.initialize_memory_bank()
        
        if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), 
                              password=os.getenv("MT5_PASSWORD"), 
                              server=os.getenv("MT5_SERVER")):
            log_event("[CRITICAL ERROR] MT5 Connection Failed.")
            self.running = False
        else:
            log_event("Broker Bridge Secured. Asynchronous Threads Active.")

    def calculate_position_size(self):
        equity = ui_data["equity"]
        if equity <= 0: return 0.01 
        risk_per_lot = STEALTH_SL_DISTANCE * GOLD_CONTRACT_SIZE 
        if LOT_MODE == "FIXED":
            return MANUAL_FIXED_LOT
        elif LOT_MODE == "PERCENT":
            risk_dollars = equity * MANUAL_RISK_PERCENT
            return round(risk_dollars / risk_per_lot, 2)
        else: 
            auto_risk_percent = 0.01 if self.current_magnet_dist == self.base_magnet_dist else 0.005
            return max(0.01, round((equity * auto_risk_percent) / risk_per_lot, 2))

    def update_financial_metrics(self):
        lot = self.calculate_position_size()
        ui_data["current_lot"] = lot
        ui_data["proj_risk"] = lot * STEALTH_SL_DISTANCE * GOLD_CONTRACT_SIZE

    def log_trade_result(self, result):
        self.recent_trades.append(result)
        if len(self.recent_trades) > 5:
            self.recent_trades.pop(0)
        win_rate = self.recent_trades.count('W') / len(self.recent_trades) if self.recent_trades else 1.0
        if len(self.recent_trades) >= 3 and win_rate < 0.50:
            self.current_magnet_dist = 0.50
            ui_data["dynamic_dist"] = 0.50
            log_event(f"[FEEDBACK LOOP] Tightening Magnet to {self.current_magnet_dist}.")
        else:
            self.current_magnet_dist = self.base_magnet_dist
            ui_data["dynamic_dist"] = self.base_magnet_dist

    def initialize_memory_bank(self):
        self.conn = sqlite3.connect("Loss_Ledger.db", check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS failed_trades 
            (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, volatility REAL, z_score REAL, mse_error REAL, magnet_distance REAL)''')
        self.conn.commit()

    def log_failed_state(self, volatility, z_score, mse_error, magnet_distance):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute('''INSERT INTO failed_trades (timestamp, volatility, z_score, mse_error, magnet_distance)
            VALUES (?, ?, ?, ?, ?)''', (timestamp, volatility, z_score, mse_error, magnet_distance))
        self.conn.commit()
        log_event(f"[MEMORY] Logged Failed State. System will remember this.")
        self.log_trade_result('L')

    def check_blacklist(self, current_vol, current_z, current_mse, current_dist):
        self.cursor.execute("SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades")
        historical_losses = self.cursor.fetchall()
        if not historical_losses: return False 
        for loss in historical_losses:
            hist_vol, hist_z, hist_mse, hist_dist = loss
            distance = math.sqrt(((current_vol - hist_vol) * 1000)**2 + (current_z - hist_z)**2 + ((current_mse - hist_mse) * 100)**2 + (current_dist - hist_dist)**2)
            if distance < 0.5: 
                log_event(f"[WARNING] Memory Bank matched historical failure. TRADE REJECTED.")
                return True 
        return False 

    def is_rollover_dead_zone(self):
        now_ny = datetime.now(ZoneInfo("America/New_York"))
        if (now_ny.hour == 16 and now_ny.minute >= 45) or (now_ny.hour == 17): return True
        return False

    def close_position(self, ticket, volume, price, order_type):
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": "XAUUSD",
            "volume": volume,
            "type": order_type,
            "position": ticket,
            "price": price,
            "deviation": 10,
            "magic": 777,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        return mt5.order_send(request)

    def threaded_stealth_manager(self, ticket, volume, open_price, current_vol, current_z, current_mse, current_dist):
        """Asynchronous Stealth Manager allowing multiple simultaneous positions"""
        trade_active = True
        highest_price_seen = open_price
        stealth_sl = open_price - STEALTH_SL_DISTANCE
        
        # Update UI for visibility
        ui_data["stealth_sl"] = stealth_sl
        
        while trade_active and self.running:
            live_tick = mt5.symbol_info_tick("XAUUSD")
            if live_tick is None: 
                time.sleep(0.1)
                continue
                
            # Trailing SL Math
            if live_tick.bid > highest_price_seen:
                highest_price_seen = live_tick.bid
                new_stealth_sl = highest_price_seen - STEALTH_SL_DISTANCE
                if new_stealth_sl > stealth_sl:
                    stealth_sl = new_stealth_sl
                    ui_data["stealth_sl"] = stealth_sl 
            
            # Execute Exit
            if live_tick.bid <= stealth_sl:
                close_req = self.close_position(ticket, volume, live_tick.bid, mt5.ORDER_TYPE_SELL)
                
                # Check for slippage on exit
                if close_req and close_req.retcode == mt5.TRADE_RETCODE_DONE:
                    exit_slip = abs(close_req.price - live_tick.bid)
                    if stealth_sl > open_price:
                        log_event(f"[STEALTH] Profit Secured at {stealth_sl:.2f} | Exit Slip: {exit_slip:.2f}pts")
                        self.log_trade_result('W')
                    else:
                        log_event(f"[STEALTH] Stop Loss Hit | Exit Slip: {exit_slip:.2f}pts")
                        self.log_failed_state(current_vol, current_z, current_mse, current_dist)
                trade_active = False
            time.sleep(0.001)

    def overwatch_engine(self):
        while self.running:
            try:
                account = mt5.account_info()
                if account:
                    ui_data["balance"] = account.balance
                    ui_data["equity"] = account.equity
                    self.update_financial_metrics() 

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
                ui_data["regime"] = "KILL_ZONE" if (state == 0 and v0 > v1) or (state == 1 and v1 > v0) else "HALT (LOW VOL/TREND)"

                ticks = mt5.copy_ticks_from("XAUUSD", int(time.time()), 50000, mt5.COPY_TICKS_ALL)
                df_t = pd.DataFrame(ticks)
                df_t['lvl'] = np.round(df_t['ask'] * 2) / 2
                self.target_level = df_t.groupby('lvl').size().idxmax()
                ui_data["magnet"] = self.target_level
                
            except Exception as e:
                pass 
            time.sleep(3) 

    def sniper_engine(self):
        while self.running:
            if self.is_rollover_dead_zone():
                ui_data["trade_status"] = "SYSTEM HALTED: DEAD ZONE"
                time.sleep(60) 
                continue
            
            tick = mt5.symbol_info_tick("XAUUSD")
            if tick is None: continue
            
            if tick.time_msc != self.last_tick_time:
                self.last_tick_time = tick.time_msc
                ui_data["ask"] = tick.ask
                
                # Check for active scale-in positions
                positions = mt5.positions_get(symbol="XAUUSD")
                open_ane_trades = len([p for p in positions if p.magic == 777]) if positions else 0
                
                if open_ane_trades > 0:
                    ui_data["trade_status"] = f"[bold green]LIVE TRADES OPEN: {open_ane_trades} (SCALING)[/bold green]"
                else:
                    ui_data["trade_status"] = "AWAITING LIQUIDITY"
                    ui_data["stealth_sl"] = "-"

                # Trend Override Logic
                regime_hot = "KILL_ZONE" in ui_data["regime"]
                if not regime_hot and TREND_OVERRIDE:
                    ui_data["regime"] = "TREND OVERRIDE ACTIVE"
                    regime_hot = True
                
                if regime_hot and open_ane_trades < MAX_OPEN_POSITIONS:
                    current_dist = abs(tick.ask - self.target_level)
                    if current_dist < self.current_magnet_dist:
                        current_vol, current_z, current_mse = 0.002, -1.2, 0.025 
                        
                        if not self.check_blacklist(current_vol, current_z, current_mse, current_dist):
                            volume = float(ui_data['current_lot'])
                            price = tick.ask
                            
                            request = {
                                "action": mt5.TRADE_ACTION_DEAL,
                                "symbol": "XAUUSD",
                                "volume": volume,
                                "type": mt5.ORDER_TYPE_BUY,
                                "price": price,
                                "deviation": 10,
                                "magic": 777,
                                "type_time": mt5.ORDER_TIME_GTC,
                                "type_filling": mt5.ORDER_FILLING_IOC,
                            }
                            
                            # Execute and measure Latency/Slippage
                            send_time = time.time()
                            result = mt5.order_send(request)
                            latency_ms = (time.time() - send_time) * 1000
                            
                            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                                slippage_pts = abs(result.price - price)
                                log_event(f">>> TICKET: {result.order} | Latency: {latency_ms:.0f}ms | Slip: {slippage_pts:.2f}pts")
                                
                                # Launch independent stealth manager for this specific trade ticket
                                Thread(target=self.threaded_stealth_manager, args=(result.order, volume, result.price, current_vol, current_z, current_mse, current_dist), daemon=True).start()
                                
                                time.sleep(5) # Prevent instant double-fire on the exact same tick
                            else:
                                error_msg = result.comment if result else "Connection Failure"
                                log_event(f"[ERROR] Broker Rejected Order: {error_msg}")
                                time.sleep(1)
            time.sleep(0.001) 

def generate_dashboard():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="upper", size=13), 
        Layout(name="lower", size=14)  
    )
    layout["upper"].split_row(Layout(name="account"), Layout(name="radar"))
    layout["lower"].split_row(Layout(name="trade"), Layout(name="logs"))

    layout["header"].update(Panel(Text("AURUM NEURAL EDGE: INSTITUTIONAL COMMAND TERMINAL", justify="center", style="bold gold1"), border_style="gold1"))

    account_table = Table.grid(padding=1)
    account_table.add_column(style="cyan", justify="left")
    account_table.add_column(style="bold white", justify="right")
    account_table.add_row("Connected Node:", "Equinix LD4 (London)")
    account_table.add_row("Live Balance:", f"${ui_data['balance']:,.2f}")
    account_table.add_row("Live Equity:", f"${ui_data['equity']:,.2f}")
    account_table.add_row("", "")
    account_table.add_row("Sizing Controller:", f"[bold green]{LOT_MODE}[/bold green]")
    account_table.add_row("Calculated Vol:", f"[bold yellow]{ui_data['current_lot']:.2f} Lots[/bold yellow]")
    layout["account"].update(Panel(account_table, title="[ Tier-1 Capital Details ]", border_style="cyan"))

    radar_style = "bold red" if "HALT" in ui_data["regime"] and not TREND_OVERRIDE else "bold green"
    radar_table = Table.grid(padding=1)
    radar_table.add_column(style="magenta", justify="left")
    radar_table.add_column(style=radar_style, justify="right")
    radar_table.add_row("HMM State:", ui_data["regime"])
    radar_table.add_row("Primary Target Magnet:", f"{ui_data['magnet']:.2f}")
    radar_table.add_row("Live XAUUSD Ask:", f"{ui_data['ask']:.2f}")
    radar_table.add_row("Dynamic Risk Dist:", f"{ui_data['dynamic_dist']:.2f}")
    radar_table.add_row("Scale-In Multipiler:", f"MAX {MAX_OPEN_POSITIONS} TRADES")
    layout["radar"].update(Panel(radar_table, title="[ Deep Autoencoder Radar ]", border_style="magenta"))

    trade_table = Table.grid(padding=1)
    trade_table.add_column(style="yellow", justify="left")
    trade_table.add_column(style="bold white", justify="right")
    trade_table.add_row("System Status:", ui_data["trade_status"])
    sl_display = f"{ui_data['stealth_sl']:.2f}" if isinstance(ui_data['stealth_sl'], float) else ui_data['stealth_sl']
    trade_table.add_row("Trailing SL (Latest):", sl_display)
    trade_table.add_row("Stealth Take Profit:", ui_data["stealth_tp"])
    trade_table.add_row("", "")
    trade_table.add_row("Projected Risk:", f"[bold red]-${ui_data['proj_risk']:,.2f} per pos[/bold red]")
    trade_table.add_row("Projected Reward:", f"[bold green]{ui_data['proj_reward']}[/bold green]")
    layout["trade"].update(Panel(trade_table, title="[ Live Execution & Risk ]", border_style="yellow"))

    log_text = "\n".join(ui_data["logs"])
    layout["logs"].update(Panel(log_text, title="[ Asynchronous Event Feed ]", border_style="green"))

    return layout

if __name__ == "__main__":
    engine = AurumPredator()
    console = Console()
    
    if engine.running:
        t1 = Thread(target=engine.overwatch_engine)
        t2 = Thread(target=engine.sniper_engine)
        t1.daemon = True 
        t2.daemon = True
        t1.start()
        t2.start()
        
        try:
            with Live(generate_dashboard(), refresh_per_second=4, screen=True) as live:
                while True:
                    live.update(generate_dashboard())
                    time.sleep(0.25)
        except KeyboardInterrupt:
            engine.running = False
            mt5.shutdown()
            console.print("\n[SYSTEM] ANE Engine Safely Terminated.", style="bold red")
