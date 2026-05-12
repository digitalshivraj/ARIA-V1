import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
import sqlite3
import math
from threading import Thread
from datetime import datetime, timedelta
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
# [ MASTER CONFIGURATION: KINETIC GUARD CORE (v16.3) ]
# =====================================================================
LOT_MODE = "FIXED"            
MANUAL_FIXED_LOT = 0.01       

STEALTH_SL_DISTANCE = 4.00    
TRAIL_ACTIVATION = 3.00       
TIGHT_TRAIL_DIST = 2.00       
POST_TRADE_COOLDOWN = 127     

# --- RISK CIRCUIT BREAKER ---
MAX_DAILY_LOSS = 50.00        

TREND_OVERRIDE = True         
MAX_OPEN_POSITIONS = 1        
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
    "current_lot": MANUAL_FIXED_LOT,
    "proj_risk": 0.0,
    "daily_pnl": 0.0,
    "kill_switch": "ARMED (SAFE)",
    "contract_size": 100.0,
    "logs": ["[SYSTEM] ANE v16.3 Kinetic Core Booted."]
}

def log_event(message):
    time_str = datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S")
    ui_data["logs"].append(f"[NY {time_str}] {message}")
    if len(ui_data["logs"]) > 8:
        ui_data["logs"].pop(0)

class AurumPredator:
    def __init__(self):
        load_dotenv()
        self.running = True
        self.target_level = 0.0
        self.last_tick_time = 0
        self.last_trade_close_time = 0 
        self.base_magnet_dist = SHALLOW_MAGNET
        self.current_magnet_dist = self.base_magnet_dist
        self.kill_switch_engaged = False
        
        log_event("Initializing Deep Autoencoder...")
        self.autoencoder = load_model("ANE_Liquidity_Hunter.keras")
        self.initialize_memory_bank()
        
        if not mt5.initialize(login=int(os.getenv("MT5_LOGIN")), 
                              password=os.getenv("MT5_PASSWORD"), 
                              server=os.getenv("MT5_SERVER")):
            log_event("[CRITICAL ERROR] MT5 Connection Failed.")
            self.running = False
        else:
            log_event("Broker Bridge Secured. Kinetic Vectoring Active.")
            sym_info = mt5.symbol_info("XAUUSD")
            if sym_info:
                ui_data["contract_size"] = sym_info.trade_contract_size
            self.update_financial_metrics()
            
            if mt5.market_book_add("XAUUSD"):
                log_event("L2 Order Book Stream Requested.")
            else:
                log_event("[WARNING] Broker L2 Access Denied. L1 Proxy Active.")

    def update_financial_metrics(self):
        ui_data["current_lot"] = MANUAL_FIXED_LOT
        ui_data["proj_risk"] = MANUAL_FIXED_LOT * STEALTH_SL_DISTANCE * ui_data["contract_size"]

    def audit_daily_pnl(self):
        ny_now = datetime.now(ZoneInfo("America/New_York"))
        today_start = datetime(ny_now.year, ny_now.month, ny_now.day, tzinfo=ZoneInfo("America/New_York"))
        
        deals = mt5.history_deals_get(today_start, ny_now + timedelta(days=1))
        daily_total = 0.0
        
        if deals:
            for deal in deals:
                if deal.magic == 777 and deal.symbol == "XAUUSD":
                    daily_total += (deal.profit + deal.commission + deal.swap)
        
        ui_data["daily_pnl"] = daily_total
        
        if daily_total <= -MAX_DAILY_LOSS:
            self.kill_switch_engaged = True
            ui_data["kill_switch"] = f"[bold red]HALTED: LOSS CAP HIT (-${abs(daily_total):.2f})[/bold red]"
        else:
            self.kill_switch_engaged = False
            ui_data["kill_switch"] = f"[bold green]ARMED (SAFE)[/bold green]"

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
            "comment": "ANE_V16.3_CLOSE",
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
        commission_offset_price = open_price + 0.25 
        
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

            if current_profit_dist >= TRAIL_ACTIVATION:
                if not profit_locked:
                    log_event("[STEALTH] Commission Secured. Shadowing Trend.")
                    profit_locked = True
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
                        log_event(f"[STEALTH] Alpha Locked at {stealth_sl:.2f}")
                    else:
                        log_event(f"[STEALTH] SL Hit. Capital Guard Monitored.")
                        timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
                        self.cursor.execute('''INSERT INTO failed_trades (timestamp, volatility, z_score, mse_error, magnet_distance) VALUES (?, ?, ?, ?, ?)''', (timestamp, current_vol, current_z, current_mse, current_dist))
                        self.conn.commit()
                
                self.audit_daily_pnl() 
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
                    self.audit_daily_pnl()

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

                # --- INSTUTIONAL KINETIC MAGNET (TIME-DECAY) ---
                ticks = mt5.copy_ticks_from("XAUUSD", int(time.time()), 50000, mt5.COPY_TICKS_ALL)
                if ticks is not None and len(ticks) > 0:
                    df_t = pd.DataFrame(ticks)
                    current_time_sec = time.time()
                    
                    # 1. Calculate the age of each tick in seconds
                    df_t['age'] = current_time_sec - df_t['time']
                    
                    # 2. Apply Exponential Half-Life (2 Hours = 7200 seconds)
                    half_life = 7200 
                    decay_rate = np.log(2) / half_life
                    df_t['weight'] = np.exp(-decay_rate * df_t['age'])
                    
                    # 3. Session Anchoring / Momentum Boost
                    # Ticks generated within the last 1 hour (3600s) receive a 3x massive weight multiplier
                    df_t['weight'] = np.where(df_t['age'] < 3600, df_t['weight'] * 3.0, df_t['weight'])
                    
                    # 4. Group by Price Level and Calculate Weighted Volume
                    df_t['lvl'] = np.round(df_t['ask'] * 2) / 2
                    weighted_volume_profile = df_t.groupby('lvl')['weight'].sum()
                    
                    # 5. Extract the True Kinetic Point of Control
                    self.target_level = weighted_volume_profile.idxmax()
                    ui_data["magnet"] = self.target_level
                    
                    # --- KINETIC RADAR HEARTBEAT ---
                    live_tick = mt5.symbol_info_tick("XAUUSD")
                    if live_tick:
                        gap = abs(live_tick.ask - self.target_level)
                        log_event(f"[RADAR] Magnet: {self.target_level:.2f} | Gap: {gap:.2f} pts")
                
            except Exception as e:
                pass 
            time.sleep(3) 

    def sniper_engine(self):
        while self.running:
            if self.kill_switch_engaged:
                ui_data["trade_status"] = "[bold red]HALTED: DAILY LOSS CAP HIT[/bold red]"
                time.sleep(10)
                continue

            if self.is_rollover_dead_zone():
                ui_data["trade_status"] = "SYSTEM HALTED: NY DEAD ZONE"
                time.sleep(60) 
                continue
            
            time_since_last_trade = time.time() - self.last_trade_close_time
            if time_since_last_trade < POST_TRADE_COOLDOWN:
                remaining_time = int(POST_TRADE_COOLDOWN - time_since_last_trade)
                ui_data["trade_status"] = f"[bold yellow]ASYMMETRIC COOLDOWN: {remaining_time}s[/bold yellow]"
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
                    ui_data["trade_status"] = f"[bold cyan]MFT ENGAGED: TRADE ACTIVE[/bold cyan]"
                else:
                    ui_data["trade_status"] = "AWAITING QUANT ALIGNMENT" if book else "AWAITING ALIGNMENT"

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
                                "comment": "ANE_V16.3_MFT",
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
        Layout(name="lower", size=14)  
    )
    layout["upper"].split_row(Layout(name="account"), Layout(name="radar"))
    layout["lower"].split_row(Layout(name="trade"), Layout(name="logs"))

    layout["header"].update(Panel(Text("ANE v16.3: KINETIC GUARD QUANT CORE", justify="center", style="bold cyan"), border_style="cyan"))

    account_table = Table.grid(padding=1)
    account_table.add_column(style="cyan", justify="left")
    account_table.add_column(style="bold white", justify="right")
    account_table.add_row("Execution Node:", "Equinix LD4 Sync")
    account_table.add_row("Live Balance:", f"${ui_data['balance']:,.2f}")
    account_table.add_row("Live Equity:", f"${ui_data['equity']:,.2f}")
    account_table.add_row("", "")
    pnl_color = "bold green" if ui_data["daily_pnl"] >= 0 else "bold red"
    account_table.add_row(f"Daily Net PnL (Max -${MAX_DAILY_LOSS}):", f"[{pnl_color}]${ui_data['daily_pnl']:,.2f}[/{pnl_color}]")
    account_table.add_row("Kill-Switch Status:", ui_data["kill_switch"])
    layout["account"].update(Panel(account_table, title="[ Capital Guard & Risk Limit ]", border_style="cyan"))

    radar_style = "bold yellow" if "VOID" in ui_data["regime"] else "bold green"
    radar_table = Table.grid(padding=1)
    radar_table.add_column(style="magenta", justify="left")
    radar_table.add_column(style=radar_style, justify="right")
    radar_table.add_row("Tri-State Router:", ui_data["regime"])
    radar_table.add_row("HMM Confidence:", f"{ui_data['hmm_confidence']:.1f}%")
    radar_table.add_row("L2 Order Flow (OFI):", ui_data["ofi_status"])
    radar_table.add_row("Kinetic Decay Magnet:", f"{ui_data['magnet']:.2f}")
    radar_table.add_row("Global Sync Ask:", f"{ui_data['ask']:.2f}")
    layout["radar"].update(Panel(radar_table, title="[ Tri-State Master Router ]", border_style="magenta"))

    trade_table = Table.grid(padding=1)
    trade_table.add_column(style="yellow", justify="left")
    trade_table.add_column(style="bold white", justify="right")
    trade_table.add_row("Agent Status:", ui_data["trade_status"])
    sl_display = f"{ui_data['stealth_sl']:.2f}" if isinstance(ui_data['stealth_sl'], float) else ui_data['stealth_sl']
    trade_table.add_row("Wave Rider Trail:", sl_display)
    trade_table.add_row("Volume Fixed To:", f"{ui_data['current_lot']} Lots")
    trade_table.add_row("", "")
    trade_table.add_row("Max Risk Exposure:", f"[bold red]-${ui_data['proj_risk']:,.2f}[/bold red]")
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
