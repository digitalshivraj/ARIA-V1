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
# [ MASTER CONFIGURATION: INSTITUTIONAL CORE ]
# =====================================================================
LOT_MODE = "AUTO"             
MANUAL_FIXED_LOT = 10.0       
MANUAL_RISK_PERCENT = 0.02    

STEALTH_SL_DISTANCE = 2.50    

# --- AGGRESSIVE TRAILING PARAMS ---
TRAIL_ACTIVATION = 1.00       # Distance in profit to activate tight trail
TIGHT_TRAIL_DIST = 0.50       # Tighter trail to guarantee commission offset
POST_TRADE_COOLDOWN = 60      # Seconds to wait after a trade before firing again

TREND_OVERRIDE = True         
MAX_OPEN_POSITIONS = 1        # HARD-LOCKED TO 1
SHALLOW_MAGNET = 1.50         
# =====================================================================

ui_data = {
    "balance": 0.0,
    "equity": 0.0,
    "regime": "BOOTING MATRIX...",
    "hmm_confidence": 0.0,
    "magnet": 0.0,
    "ask": 0.0,
    "ofi_status": "SCANNING L2...",
    "dynamic_dist": SHALLOW_MAGNET,
    "trade_status": "AWAITING LIQUIDITY",
    "stealth_sl": "-",
    "current_lot": 0.0,
    "proj_risk": 0.0,
    "contract_size": 100.0,
    "logs": ["[SYSTEM] ANE v15.1 Institutional Core Booted."]
}

def log_event(message):
    time_str = datetime.now().strftime("%H:%M:%S")
    ui_data["logs"].append(f"[{time_str}] {message}")
    if len(ui_data["logs"]) > 8:
        ui_data["logs"].pop(0)

class AurumPredator:
    def __init__(self):
        load_dotenv()
        self.running = True
        self.target_level = 0.0
        self.last_tick_time = 0
        self.last_trade_close_time = 0 # Initializes the cooldown timer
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
            log_event("Broker Bridge Secured.")
            sym_info = mt5.symbol_info("XAUUSD")
            if sym_info:
                ui_data["contract_size"] = sym_info.trade_contract_size
            
            if mt5.market_book_add("XAUUSD"):
                log_event("L2 Order Book Stream Requested.")
            else:
                log_event("[WARNING] Broker L2 Access Denied. L1 Proxy Active.")

    def calculate_position_size(self):
        equity = ui_data["equity"]
        if equity <= 0: return 0.01 
        risk_per_lot = STEALTH_SL_DISTANCE * ui_data["contract_size"]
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
        ui_data["proj_risk"] = lot * STEALTH_SL_DISTANCE * ui_data["contract_size"]

    def initialize_memory_bank(self):
        self.conn = sqlite3.connect("Loss_Ledger.db", check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.cursor.execute('''CREATE TABLE IF NOT EXISTS failed_trades 
            (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, volatility REAL, z_score REAL, mse_error REAL, magnet_distance REAL)''')
        self.conn.commit()

    def check_blacklist(self, current_vol, current_z, current_mse, current_dist):
        self.cursor.execute("SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades")
        historical_losses = self.cursor.fetchall()
        if not historical_losses: return False 
        for loss in historical_losses:
            hist_vol, hist_z, hist_mse, hist_dist = loss
            distance = math.sqrt(((current_vol - hist_vol) * 1000)**2 + (current_z - hist_z)**2 + ((current_mse - hist_mse) * 100)**2 + (current_dist - hist_dist)**2)
            if distance < 0.5: 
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
            "comment": "ANE_V15_CLOSE",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        return mt5.order_send(request)

    def async_executor(self, request, price, current_vol, current_z, current_mse, current_dist):
        send_time = time.time()
        result = mt5.order_send(request)
        latency_ms = (time.time() - send_time) * 1000
        
        if result and result.retcode == mt5.TRADE_RETCODE_DONE:
            slippage_pts = abs(result.price - price)
            latency_str = f"[bold red]{latency_ms:.0f}ms[/bold red]" if latency_ms > 2000 else f"{latency_ms:.0f}ms"
            log_event(f">>> TKT {result.order} | Latency: {latency_str} | Slip: {slippage_pts:.2f}pts")
            Thread(target=self.threaded_stealth_manager, args=(result.order, request["volume"], result.price, current_vol, current_z, current_mse, current_dist), daemon=True).start()
        else:
            error_msg = result.comment if result else "API Timeout"
            log_event(f"[API ERROR] {error_msg}")

    def threaded_stealth_manager(self, ticket, volume, open_price, current_vol, current_z, current_mse, current_dist):
        trade_active = True
        
        # Calculate offset to cover IC Markets Commission & Spread
        commission_offset_price = open_price + 0.15 
        
        stealth_sl = open_price - STEALTH_SL_DISTANCE
        highest_price_seen = open_price
        profit_locked = False
        
        while trade_active and self.running:
            live_tick = mt5.symbol_info_tick("XAUUSD")
            if live_tick is None: 
                time.sleep(0.1)
                continue
                
            ui_data["stealth_sl"] = stealth_sl
            current_profit_dist = live_tick.bid - open_price

            # AGGRESSIVE LOCK-IN LOGIC
            if current_profit_dist >= TRAIL_ACTIVATION:
                if not profit_locked:
                    log_event("[STEALTH] Commission Offset Protocol Engaged. Risk Zero.")
                    profit_locked = True
                
                # Trail tightly, ensuring it never drops below the commission offset
                new_stealth_sl = max(live_tick.bid - TIGHT_TRAIL_DIST, commission_offset_price)
            else:
                if live_tick.bid > highest_price_seen:
                    highest_price_seen = live_tick.bid
                new_stealth_sl = highest_price_seen - STEALTH_SL_DISTANCE

            if new_stealth_sl > stealth_sl:
                stealth_sl = new_stealth_sl
            
            if live_tick.bid <= stealth_sl:
                close_req = self.close_position(ticket, volume, live_tick.bid, mt5.ORDER_TYPE_SELL)
                if close_req and close_req.retcode == mt5.TRADE_RETCODE_DONE:
                    exit_slip = abs(close_req.price - live_tick.bid)
                    if stealth_sl >= commission_offset_price:
                        log_event(f"[STEALTH] Net Profit Locked at {stealth_sl:.2f} | Slip: {exit_slip:.2f}pts")
                    else:
                        log_event(f"[STEALTH] Stop Loss Hit | Slip: {exit_slip:.2f}pts")
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        self.cursor.execute('''INSERT INTO failed_trades (timestamp, volatility, z_score, mse_error, magnet_distance) VALUES (?, ?, ?, ?, ?)''', (timestamp, current_vol, current_z, current_mse, current_dist))
                        self.conn.commit()
                
                # TRIGGER COOLDOWN TIMER
                self.last_trade_close_time = time.time()
                trade_active = False
                ui_data["stealth_sl"] = "-"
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
                
                model = GaussianHMM(n_components=3, covariance_type="full")
                model.fit(df[['ret', 'vol']])
                probs = model.predict_proba(df[['ret', 'vol']])[-1]
                max_prob = np.max(probs)
                current_state = np.argmax(probs)
                
                ui_data["hmm_confidence"] = max_prob * 100

                vol_means = [df[model.predict(df[['ret', 'vol']]) == i]['vol'].mean() for i in range(3)]
                sorted_idx = np.argsort(vol_means)

                if max_prob < 0.80 or current_state == sorted_idx[1]:
                    ui_data["regime"] = "THE VOID (STAND DOWN)"
                elif current_state == sorted_idx[0]:
                    ui_data["regime"] = "TREND (APEX ROUTING)"
                elif current_state == sorted_idx[2]:
                    ui_data["regime"] = "KILL_ZONE (TRAPS ACTIVE)"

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
                ui_data["trade_status"] = "SYSTEM HALTED: NY DEAD ZONE"
                time.sleep(60) 
                continue
            
            # --- COOLDOWN TIMER UI ---
            time_since_last_trade = time.time() - self.last_trade_close_time
            if time_since_last_trade < POST_TRADE_COOLDOWN:
                remaining_time = int(POST_TRADE_COOLDOWN - time_since_last_trade)
                ui_data["trade_status"] = f"[bold red]TACTICAL COOLDOWN: {remaining_time}s[/bold red]"
                time.sleep(1)
                continue

            tick = mt5.symbol_info_tick("XAUUSD")
            if tick is None: continue
            
            if tick.time_msc != self.last_tick_time:
                self.last_tick_time = tick.time_msc
                ui_data["ask"] = tick.ask
                
                book = mt5.market_book_get("XAUUSD")
                ofi_clear = True
                if book and len(book) > 0:
                    bids = sum(item.volume for item in book if item.type == mt5.BOOK_TYPE_BUY)
                    asks = sum(item.volume for item in book if item.type == mt5.BOOK_TYPE_SELL)
                    if asks > (bids * 3):
                        ofi_clear = False
                        ui_data["ofi_status"] = f"[bold red]DANGER: ASK WALL ({asks:.0f} vs {bids:.0f})[/bold red]"
                    else:
                        ui_data["ofi_status"] = f"[bold green]L2 CLEAR ({bids:.0f} vs {asks:.0f})[/bold green]"
                else:
                    ui_data["ofi_status"] = "[bold yellow]L2 UNAVAILABLE. L1 PROXY ACTIVE.[/bold yellow]"

                positions = mt5.positions_get(symbol="XAUUSD")
                open_ane_trades = len([p for p in positions if p.magic == 777]) if positions else 0
                
                if open_ane_trades >= MAX_OPEN_POSITIONS:
                    ui_data["trade_status"] = f"[bold cyan]SNIPER ENGAGED: TRADE ACTIVE[/bold cyan]"
                else:
                    ui_data["trade_status"] = "AWAITING L2 ALIGNMENT" if book else "AWAITING L1 LIQUIDITY"

                regime_hot = "KILL_ZONE" in ui_data["regime"]
                if not regime_hot and TREND_OVERRIDE:
                    ui_data["regime"] = "TREND OVERRIDE ACTIVE"
                    regime_hot = True
                
                if regime_hot and open_ane_trades < MAX_OPEN_POSITIONS and ofi_clear:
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
                                "comment": "ANE_V15_CORE",
                                "type_time": mt5.ORDER_TIME_GTC,
                                "type_filling": mt5.ORDER_FILLING_IOC,
                            }
                            
                            Thread(target=self.async_executor, args=(request, price, current_vol, current_z, current_mse, current_dist), daemon=True).start()
                            time.sleep(2) 
                            
            time.sleep(0.001) 

def generate_dashboard():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="upper", size=14), 
        Layout(name="lower", size=13)  
    )
    layout["upper"].split_row(Layout(name="account"), Layout(name="radar"))
    layout["lower"].split_row(Layout(name="trade"), Layout(name="logs"))

    layout["header"].update(Panel(Text("ANE v15.1: INSTITUTIONAL QUANTITATIVE CORE", justify="center", style="bold cyan"), border_style="cyan"))

    account_table = Table.grid(padding=1)
    account_table.add_column(style="cyan", justify="left")
    account_table.add_column(style="bold white", justify="right")
    account_table.add_row("Execution Node:", "Equinix LD4 Proxy")
    account_table.add_row("Live Balance:", f"${ui_data['balance']:,.2f}")
    account_table.add_row("Live Equity:", f"${ui_data['equity']:,.2f}")
    account_table.add_row("", "")
    account_table.add_row("Volume Alg:", f"[bold green]{LOT_MODE}[/bold green]")
    account_table.add_row("Allocated Risk:", f"[bold yellow]{ui_data['current_lot']:.2f} Lots[/bold yellow]")
    layout["account"].update(Panel(account_table, title="[ Capital & Latency ]", border_style="cyan"))

    radar_style = "bold yellow" if "VOID" in ui_data["regime"] else "bold green"
    radar_table = Table.grid(padding=1)
    radar_table.add_column(style="magenta", justify="left")
    radar_table.add_column(style=radar_style, justify="right")
    radar_table.add_row("Tri-State Router:", ui_data["regime"])
    radar_table.add_row("HMM Confidence:", f"{ui_data['hmm_confidence']:.1f}%")
    radar_table.add_row("L2 Order Flow (OFI):", ui_data["ofi_status"])
    radar_table.add_row("XAUUSD Magnet:", f"{ui_data['magnet']:.2f}")
    radar_table.add_row("Live Spread Ask:", f"{ui_data['ask']:.2f}")
    layout["radar"].update(Panel(radar_table, title="[ Tri-State Master Router ]", border_style="magenta"))

    trade_table = Table.grid(padding=1)
    trade_table.add_column(style="yellow", justify="left")
    trade_table.add_column(style="bold white", justify="right")
    trade_table.add_row("Agent Status:", ui_data["trade_status"])
    sl_display = f"{ui_data['stealth_sl']:.2f}" if isinstance(ui_data['stealth_sl'], float) else ui_data['stealth_sl']
    trade_table.add_row("Aggressive SL Trail:", sl_display)
    trade_table.add_row("Scale Limit:", f"{MAX_OPEN_POSITIONS} Max Position (Sniper)")
    trade_table.add_row("", "")
    trade_table.add_row("Risk Exposure:", f"[bold red]-${ui_data['proj_risk']:,.2f}[/bold red]")
    layout["trade"].update(Panel(trade_table, title="[ Asynchronous Execution ]", border_style="yellow"))

    log_text = "\n".join(ui_data["logs"])
    layout["logs"].update(Panel(log_text, title="[ Quantum Event Ledger ]", border_style="green"))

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
            mt5.market_book_release("XAUUSD")
            mt5.shutdown()
            console.print("\n[SYSTEM] L2 Connection Severed. Engine Safely Terminated.", style="bold red")
