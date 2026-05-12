import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
import random
import sqlite3
import math
import subprocess
import joblib
from threading import Thread, Lock
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Final, Optional, Tuple
from hmmlearn.hmm import GaussianHMM
from tensorflow.keras.models import load_model
from dotenv import load_dotenv
from pathlib import Path

# === PROJECT PATH ANCHOR ===
# Bot lives in: <PROJECT_ROOT>/core/ANE_V18_Pro.py
# All file paths are resolved relative to PROJECT_ROOT so the bot
# works no matter where it is launched from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR   = PROJECT_ROOT / "models"
LIVE_DIR     = PROJECT_ROOT / "live"
DATA_DIR     = PROJECT_ROOT / "data"
# ===========================

from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.console import Console
from rich.text import Text

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# =====================================================================
# [ MASTER CONFIGURATION: ANE V18 PRO (DUAL ENGINE) ]
# =====================================================================
LOT_MODE:               Final[str]   = "FIXED"
MANUAL_FIXED_LOT:       Final[float] = 0.01

# --- RISK PARAMETERS ---
MAX_SESSION_LOSS:       Final[float] = 90.00    
CIRCUIT_BREAKER_LOSSES: Final[int]   = 3        
CIRCUIT_BREAKER_PAUSE:  Final[int]   = 2700     # 45 minutes

# --- VALUE SNIPER (RANGE) PARAMS ---
RANGE_COOLDOWN:         Final[int]   = 360      
RANGE_TRAIL_ACT:        Final[float] = 2.50     
RANGE_TP_MULT:          Final[float] = 2.5      
TIGHT_TRAIL_DIST:       Final[float] = 0.50     
SHALLOW_MAGNET:         Final[float] = 5.00     
MIN_M1_SLOPE:           Final[float] = 0.00015  # Noise filter for M1 crossover

# --- MOMENTUM RIDER (TREND) PARAMS ---
TREND_OVERRIDE:         Final[bool]  = True     
TREND_COOLDOWN:         Final[int]   = 90       
TREND_TRAIL_ACT:        Final[float] = 3.00     
TREND_TP_MULT:          Final[float] = 4.0      
ADX_MIN_TREND:          Final[float] = 20.0     
H1_EMA_PERIOD:          Final[int]   = 20       
M5_EMA_PERIOD:          Final[int]   = 20       
M5_PULLBACK_BAND:       Final[float] = 1.50     

# --- SYSTEM LIMITS ---
MAX_OPEN_POSITIONS:     Final[int]   = 1        
MAX_SPREAD_ALLOWED:     Final[float] = 3.00     
OFI_WALL_MULTIPLIER:    Final[float] = 5.0      
HMM_RETRAIN_SECS:       Final[int]   = 3600     
HMM_MIN_CONFIDENCE:     Final[float] = 0.60     
CLOSE_MAX_RETRIES:      Final[int]   = 5        
CLOSE_RETRY_DELAY:      Final[float] = 0.5      

MAGIC_NUMBER:           Final[int]   = 777
SYMBOL:                 Final[str]   = "XAUUSD"

_BL_VOL_SCALE:          Final[float] = 1000.0
_BL_MSE_SCALE:          Final[float] = 100.0
_BL_DISTANCE_THRESH:    Final[float] = 0.5
# =====================================================================

# ── Locks ─────────────────────────────────────────────────────────────
ui_lock         = Lock()   
db_lock         = Lock()   
state_lock      = Lock()   
hmm_lock        = Lock()   
trade_exec_lock = Lock()   

# ── Shared UI state ───────────────────────────────────────────────────
ui_data = {
    "balance":        0.0,
    "equity":         0.0,
    "regime":         "BOOTING MATRIX...",
    "hmm_confidence": 0.0,
    "magnet":         0.0,
    "ask":            0.0,
    "bid":            0.0,
    "spread":         0.0,
    "ofi_status":     "SCANNING L2...",
    "trade_status":   "AWAITING LIQUIDITY",
    "stealth_sl":     "-",
    "current_lot":    MANUAL_FIXED_LOT,
    "proj_risk":      0.0,
    "session_pnl":    0.0,
    "kill_switch":    "ARMED (SAFE)",
    "contract_size":  100.0,
    "logs":           ["[SYSTEM] ANE V18 Pro Booted. Dual Engine Active."],
}

def log_event(message: str) -> None:
    time_str = datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S")
    with ui_lock:
        ui_data["logs"].append(f"[NY {time_str}] {message}")
        if len(ui_data["logs"]) > 8:
            ui_data["logs"].pop(0)

def _load_and_validate_env() -> Tuple[int, str, str, str]:
    load_dotenv()
    login_raw  = os.getenv("MT5_LOGIN")
    password   = os.getenv("MT5_PASSWORD")
    server     = os.getenv("MT5_SERVER")
    mt5_path   = os.getenv("MT5_PATH")  
    
    missing = [k for k, v in
               [("MT5_LOGIN", login_raw), ("MT5_PASSWORD", password), ("MT5_SERVER", server), ("MT5_PATH", mt5_path)]
               if not v]
    if missing:
        raise EnvironmentError(f"[CRITICAL] Missing environment variable(s): {', '.join(missing)}")
    try:
        login = int(login_raw)
    except ValueError:
        raise EnvironmentError(f"[CRITICAL] MT5_LOGIN must be an integer.")
    return login, password, server, mt5_path

def _init_db() -> None:
    conn = sqlite3.connect(str(LIVE_DIR / "Loss_Ledger.db"), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute('''CREATE TABLE IF NOT EXISTS failed_trades
        (id             INTEGER PRIMARY KEY AUTOINCREMENT,
         timestamp      TEXT,
         volatility     REAL,
         z_score        REAL,
         mse_error      REAL,
         magnet_distance REAL)''')
    conn.commit()
    conn.close()

def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(LIVE_DIR / "Loss_Ledger.db"), timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

# --- NEW: DUAL ENGINE HELPER FUNCTIONS ---
def _get_h1_trend_direction() -> Optional[int]:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 25)
    if rates is None or len(rates) < 22:
        return None
    df = pd.DataFrame(rates)
    ema20 = df['close'].ewm(span=H1_EMA_PERIOD, adjust=False).mean().iloc[-1]
    close = df['close'].iloc[-1]
    if close > ema20:
        return mt5.ORDER_TYPE_BUY   
    elif close < ema20:
        return mt5.ORDER_TYPE_SELL  
    return None

def _get_adx(period: int = 14) -> float:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, period * 3)
    if rates is None or len(rates) < period * 2:
        return 0.0
    df = pd.DataFrame(rates)
    df['h-l']  = df['high'] - df['low']
    df['h-pc'] = np.abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = np.abs(df['low']  - df['close'].shift(1))
    df['tr']   = df[['h-l','h-pc','l-pc']].max(axis=1)
    df['dm+']  = np.where((df['high']-df['high'].shift(1)) > (df['low'].shift(1)-df['low']),
                           np.maximum(df['high']-df['high'].shift(1), 0), 0)
    df['dm-']  = np.where((df['low'].shift(1)-df['low']) > (df['high']-df['high'].shift(1)),
                           np.maximum(df['low'].shift(1)-df['low'], 0), 0)
    atr = df['tr'].ewm(alpha=1/period, adjust=False).mean()
    di_plus  = 100 * df['dm+'].ewm(alpha=1/period, adjust=False).mean() / (atr + 1e-8)
    di_minus = 100 * df['dm-'].ewm(alpha=1/period, adjust=False).mean() / (atr + 1e-8)
    dx = 100 * np.abs(di_plus - di_minus) / (di_plus + di_minus + 1e-8)
    return float(dx.ewm(alpha=1/period, adjust=False).mean().iloc[-1])

def _get_m5_pullback_entry(h1_direction: int, tick_bid: float, tick_ask: float) -> Optional[int]:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 25)
    if rates is None or len(rates) < 22:
        return None
    df = pd.DataFrame(rates)
    m5_ema = df['close'].ewm(span=M5_EMA_PERIOD, adjust=False).mean().iloc[-1]
    
    if h1_direction == mt5.ORDER_TYPE_BUY:
        near_ema = tick_bid <= m5_ema + M5_PULLBACK_BAND
        resuming  = tick_ask > m5_ema
        if near_ema and resuming:
            return mt5.ORDER_TYPE_BUY
    else:
        near_ema = tick_ask >= m5_ema - M5_PULLBACK_BAND
        resuming  = tick_bid < m5_ema
        if near_ema and resuming:
            return mt5.ORDER_TYPE_SELL
    return None

def _extract_features(rates_len: int = 65) -> Optional[pd.DataFrame]:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, rates_len)
    if rates is None or len(rates) < 60:
        return None
    df = pd.DataFrame(rates)
    df['ret']      = np.log(df['close'] / df['close'].shift(1))
    df['vol']      = df['ret'].rolling(60).std()
    df['hl_spread'] = df['high'] - df['low']
    df['sma_dist'] = (
        (df['close'] - df['close'].rolling(60).mean())
        / (df['close'].rolling(60).std() + 1e-8)
    )
    df.dropna(inplace=True)
    return df if not df.empty else None

def _calculate_live_atr(period: int = 14) -> float:
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, period + 1)
    if rates is None or len(rates) < period:
        return 2.50  
    df = pd.DataFrame(rates)
    df['h-l'] = df['high'] - df['low']
    df['h-pc'] = np.abs(df['high'] - df['close'].shift(1))
    df['l-pc'] = np.abs(df['low'] - df['close'].shift(1))
    df['tr'] = df[['h-l', 'h-pc', 'l-pc']].max(axis=1)
    current_atr = df['tr'].rolling(period).mean().iloc[-1]
    return float(current_atr)

class AurumPredator:
    def __init__(self) -> None:
        try:
            mt5_login, mt5_password, mt5_server, mt5_path = _load_and_validate_env()
        except EnvironmentError as e:
            log_event(str(e))
            self.running = False
            return

        self.running              = True
        self._kill_switch_engaged = False
        self._target_level        = 0.0
        self._last_trade_close_t  = 0.0
        self._last_cooldown       = RANGE_COOLDOWN
        self._position_active     = False
        self.last_tick_time       = 0
        
        self._hmm_model           = None
        self._hmm_sorted_idx      = None
        self.last_hmm_train       = 0.0
        
        self._blacklist_cache       : list = []
        self._blacklist_refresh_t   = 0.0
        self._BLACKLIST_TTL         = 60.0
        
        self._consec_losses         = 0       
        self._circuit_breaker_until = 0.0     

        _init_db()

        log_event("Initializing Deep Autoencoder...")
        try:
            self.autoencoder        = load_model(str(MODELS_DIR / "ANE_Liquidity_Hunter.keras"))
            self.ae_input_features  = self.autoencoder.input_shape[-1]
            log_event(f"Autoencoder loaded. Features: {self.ae_input_features}")
        except Exception as e:
            log_event(f"[WARN] Autoencoder load failed. Math proxy active.")
            self.autoencoder       = None
            self.ae_input_features = 0

        # --- LOAD RISK SHIELD ---
        try:
            self.risk_shield = joblib.load(str(MODELS_DIR / "ANE_Risk_Shield.pkl"))
            log_event("Risk Shield (Meta-Labeler) Active and Armed.")
        except Exception as e:
            self.risk_shield = None
            log_event("[WARN] Risk Shield offline (.pkl not found).")

        if not mt5.initialize(path=mt5_path, login=mt5_login, password=mt5_password, server=mt5_server):
            log_event("[SYSTEM] MT5 closed. Forcing Terminal Boot...")
            try:
                subprocess.Popen(mt5_path)
                time.sleep(15)
                if not mt5.initialize(path=mt5_path, login=mt5_login, password=mt5_password, server=mt5_server):
                    self.running = False
                    return
            except Exception as e:
                self.running = False
                return

        log_event("Broker Bridge Secured. ANE V18 Pro Active.")
        
        sym_info = mt5.symbol_info(SYMBOL)
        if sym_info:
            with ui_lock:
                ui_data["contract_size"] = sym_info.trade_contract_size

        # --- FIXED PNL SESSION ANCHOR ---
        self.session_start_utc = datetime.now(ZoneInfo("UTC"))

        self._update_financial_metrics()
        self._audit_session_pnl()

        if mt5.market_book_add(SYMBOL):
            log_event("L2 Order Book Stream Requested.")

    @property
    def kill_switch_engaged(self) -> bool:
        with state_lock:
            return self._kill_switch_engaged

    @kill_switch_engaged.setter
    def kill_switch_engaged(self, val: bool) -> None:
        with state_lock:
            self._kill_switch_engaged = val

    def get_target_level(self) -> float:
        with state_lock:
            return self._target_level

    def set_target_level(self, val: float) -> None:
        with state_lock:
            self._target_level = val

    def get_last_trade_time(self) -> float:
        with state_lock:
            return self._last_trade_close_t

    def set_last_trade_time(self, val: float) -> None:
        with state_lock:
            self._last_trade_close_t = val

    def set_position_active(self, val: bool) -> None:
        with state_lock:
            self._position_active = val

    def is_position_active(self) -> bool:
        with state_lock:
            return self._position_active
            
    def handle_trade_result(self, win: bool) -> None:
        msg = None
        with state_lock:
            if win:
                self._consec_losses = 0
            else:
                self._consec_losses += 1
                if self._consec_losses >= CIRCUIT_BREAKER_LOSSES:
                    self._circuit_breaker_until = time.time() + CIRCUIT_BREAKER_PAUSE
                    msg = f"[CIRCUIT BREAKER] {CIRCUIT_BREAKER_LOSSES} Losses. Halting for {int(CIRCUIT_BREAKER_PAUSE/60)} mins."
        # Call log_event outside the lock to prevent deadlocks
        if msg:
            log_event(msg)

    def get_hmm_snapshot(self):
        with hmm_lock:
            return self._hmm_model, self._hmm_sorted_idx

    def set_hmm_snapshot(self, model, sorted_idx) -> None:
        with hmm_lock:
            self._hmm_model      = model
            self._hmm_sorted_idx = sorted_idx

    def _ensure_mt5_connected(self) -> bool:
        if mt5.terminal_info() is not None:
            return True
        log_event("[RECONNECT] MT5 disconnected. Attempting reconnect...")
        try:
            login, password, server, path = _load_and_validate_env()
        except EnvironmentError:
            return False
        return mt5.initialize(path=path, login=login, password=password, server=server)

    def train_hmm(self) -> None:
        try:
            df = _extract_features(rates_len=1000)
            if df is None or len(df) < 100:
                return
            feats = df[['ret', 'vol', 'hl_spread', 'sma_dist']].values
            model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100)
            model.fit(feats)
            states     = model.predict(feats)
            vol_means  = [df['vol'].values[states == i].mean() for i in range(3)]
            sorted_idx = np.argsort(vol_means)
            
            self.set_hmm_snapshot(model, sorted_idx)
            self.last_hmm_train = time.time()
            log_event("HMM Regime Matrix Updated & Locked.")
        except Exception as e:
            pass

    def _update_financial_metrics(self) -> None:
        with ui_lock:
            ui_data["current_lot"] = MANUAL_FIXED_LOT
            ui_data["proj_risk"]   = MANUAL_FIXED_LOT * 3.0 * ui_data["contract_size"]

    def _audit_session_pnl(self) -> None:
        now_utc = datetime.now(ZoneInfo("UTC"))
        deals = mt5.history_deals_get(self.session_start_utc, now_utc)
        session_total = 0.0
        
        if deals:
            for d in deals:
                if d.magic == MAGIC_NUMBER and d.symbol == SYMBOL:
                    session_total += d.profit + d.commission + d.swap
                    
        engaged = session_total <= -MAX_SESSION_LOSS
        self.kill_switch_engaged = engaged
        with ui_lock:
            ui_data["session_pnl"] = session_total
            ui_data["kill_switch"] = (
                f"[bold red]HALTED: LOSS CAP (-${abs(session_total):.2f})[/bold red]"
                if engaged else "[bold green]ARMED (SAFE)[/bold green]"
            )

    @staticmethod
    def is_rollover_dead_zone() -> bool:
        now = datetime.now(ZoneInfo("America/New_York"))
        if now.hour in (19, 20): 
            return True
        return (now.hour == 16 and now.minute >= 45) or now.hour == 17

    @staticmethod
    def _get_spread(tick) -> float:
        return round(tick.ask - tick.bid, 5)

    def _refresh_blacklist_if_needed(self) -> None:
        now = time.time()
        if now - self._blacklist_refresh_t < self._BLACKLIST_TTL:
            return
        conn = get_db_connection()
        try:
            rows = conn.execute("SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades").fetchall()
            self._blacklist_cache     = rows
            self._blacklist_refresh_t = now
        finally:
            conn.close()

    def check_blacklist(self, vol: float, z: float, mse: float, dist: float) -> bool:
        self._refresh_blacklist_if_needed()
        for hist_vol, hist_z, hist_mse, hist_dist in self._blacklist_cache:
            distance = math.sqrt(
                ((vol  - hist_vol)  * _BL_VOL_SCALE) ** 2 +
                (z      - hist_z)                      ** 2 +
                ((mse  - hist_mse)  * _BL_MSE_SCALE)  ** 2 +
                (dist  - hist_dist)                   ** 2
            )
            if distance < _BL_DISTANCE_THRESH: return True
        return False

    def _log_loss_to_db(self, vol: float, z: float, mse: float, dist: float) -> None:
        timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
        conn = get_db_connection()
        try:
            with db_lock:
                conn.execute(
                    "INSERT INTO failed_trades (timestamp, volatility, z_score, mse_error, magnet_distance) VALUES (?, ?, ?, ?, ?)",
                    (timestamp, vol, z, mse, dist)
                )
                conn.commit()
            self._blacklist_refresh_t = 0.0  
        finally:
            conn.close()

    def close_position_with_retry(self, ticket: int, volume: float, close_type: int) -> bool:
        for attempt in range(1, CLOSE_MAX_RETRIES + 1):
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                time.sleep(CLOSE_RETRY_DELAY)
                continue
            price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask
            request = {
                "action":       mt5.TRADE_ACTION_DEAL,
                "symbol":       SYMBOL,
                "volume":       volume,
                "type":         close_type,
                "position":     ticket,
                "price":        price,
                "deviation":    15,
                "magic":        MAGIC_NUMBER,
                "comment":      "ANE_V18_CLOSE", 
                "type_time":    mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            result = mt5.order_send(request)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                log_event(f"[CLOSE] Ticket {ticket} closed on attempt {attempt}.")
                return True
            time.sleep(CLOSE_RETRY_DELAY)
        log_event(f"[CLOSE] CRITICAL: Could not close ticket {ticket}.")
        return False

    def async_executor(self, request: dict, price: float, vol: float, z: float, mse: float, dist: float, atr_sl_dist: float, hard_tp: float, trail_activation: float, cooldown_to_use: int) -> None:
        send_time = time.time()
        result    = mt5.order_send(request)
        latency   = (time.time() - send_time) * 1000

        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            log_event("[API ERROR] Execution failed.")
            self.set_position_active(False)
            return

        slippage = abs(result.price - price)
        lat_str  = f"[bold red]{latency:.0f}ms[/bold red]" if latency > 2000 else f"{latency:.0f}ms"
        log_event(f">>> TKT {result.order} | Lat: {lat_str} | Slip: {slippage:.2f}pts")
        pos_ticket = self._resolve_position_ticket(result.order, request["type"])

        Thread(
            target=self.threaded_stealth_manager,
            args=(pos_ticket, result.order, request["volume"], result.price, request["type"], vol, z, mse, dist, atr_sl_dist, hard_tp, trail_activation, cooldown_to_use),
            daemon=True
        ).start()

    def _resolve_position_ticket(self, order_ticket: int, trade_type: int) -> int:
        for _ in range(20):
            positions = mt5.positions_get(symbol=SYMBOL)
            if positions:
                for p in positions:
                    if p.magic == MAGIC_NUMBER and hasattr(p, 'identifier') and p.identifier == order_ticket:
                        return p.ticket
                for p in positions:
                    if p.magic == MAGIC_NUMBER and p.type == trade_type:
                        return p.ticket
            time.sleep(0.05)
        return order_ticket

    def threaded_stealth_manager(self, pos_ticket: int, order_ticket: int, volume: float, open_price: float, trade_type: int, vol: float, z: float, mse: float, dist: float, atr_sl_dist: float, hard_tp: float, trail_activation: float, cooldown_to_use: int) -> None:
        trade_active  = True
        profit_locked = False
        tp_hit        = False
        
        if trade_type == mt5.ORDER_TYPE_BUY:
            commission_offset = open_price + 0.25
            stealth_sl        = open_price - atr_sl_dist 
            extreme_price     = open_price
        else:
            commission_offset = open_price - 0.25
            stealth_sl        = open_price + atr_sl_dist 
            extreme_price     = open_price

        try:
            while trade_active:
                if not self.running:
                    close_type = mt5.ORDER_TYPE_SELL if trade_type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
                    self.close_position_with_retry(pos_ticket, volume, close_type)
                    break

                positions = mt5.positions_get(symbol=SYMBOL)
                active_tickets = {p.ticket for p in positions} if positions else set()
                if pos_ticket not in active_tickets:
                    self._audit_session_pnl()
                    break

                tick = mt5.symbol_info_tick(SYMBOL)
                if tick is None:
                    time.sleep(0.05)
                    continue

                with ui_lock: ui_data["stealth_sl"] = stealth_sl
                
                if hard_tp != 0.0:
                    if trade_type == mt5.ORDER_TYPE_BUY and tick.bid >= hard_tp:
                        tp_hit = True
                    elif trade_type == mt5.ORDER_TYPE_SELL and tick.ask <= hard_tp:
                        tp_hit = True

                if trade_type == mt5.ORDER_TYPE_BUY:
                    profit_dist = tick.bid - open_price
                    if profit_dist >= trail_activation:
                        if not profit_locked:
                            log_event("[STEALTH] Secured. Shadowing Bull Trend.")
                            profit_locked = True
                        new_sl = max(tick.bid - TIGHT_TRAIL_DIST, commission_offset)
                    else:
                        if tick.bid > extreme_price: extreme_price = tick.bid
                        new_sl = extreme_price - atr_sl_dist 

                    if new_sl > stealth_sl: stealth_sl = new_sl
                    sl_hit       = tick.bid <= stealth_sl
                    close_type   = mt5.ORDER_TYPE_SELL
                    locked_alpha = stealth_sl >= commission_offset
                else:
                    profit_dist = open_price - tick.ask
                    if profit_dist >= trail_activation:
                        if not profit_locked:
                            log_event("[STEALTH] Secured. Shadowing Bear Trend.")
                            profit_locked = True
                        new_sl = min(tick.ask + TIGHT_TRAIL_DIST, commission_offset)
                    else:
                        if tick.ask < extreme_price: extreme_price = tick.ask
                        new_sl = extreme_price + atr_sl_dist 

                    if new_sl < stealth_sl: stealth_sl = new_sl
                    sl_hit       = tick.ask >= stealth_sl
                    close_type   = mt5.ORDER_TYPE_BUY
                    locked_alpha = stealth_sl <= commission_offset

                if sl_hit or tp_hit:
                    closed = self.close_position_with_retry(pos_ticket, volume, close_type)
                    if closed:
                        if locked_alpha or tp_hit:
                            self.handle_trade_result(win=True)
                            if tp_hit: log_event("[STEALTH] Hard Take Profit hit.")
                        else:
                            self.handle_trade_result(win=False)
                            log_event(f"[STEALTH] SL Hit ({atr_sl_dist:.2f} pts). Logging Loss.")
                            self._log_loss_to_db(vol, z, mse, dist)
                    
                    self._audit_session_pnl()
                    trade_active = False

                time.sleep(0.01)
        finally:
            self.set_position_active(False)
            self.set_last_trade_time(time.time())
            with state_lock:
                self._last_cooldown = cooldown_to_use
            with ui_lock: ui_data["stealth_sl"] = "-"

    def overwatch_engine(self) -> None:
        self.train_hmm()
        while self.running:
            try:
                if not self._ensure_mt5_connected():
                    time.sleep(5)
                    continue
                
                self._update_financial_metrics()
                self._audit_session_pnl()

                if time.time() - self.last_hmm_train > HMM_RETRAIN_SECS:
                    self.train_hmm()

                hmm_model, hmm_sorted = self.get_hmm_snapshot()
                if hmm_model is not None and hmm_sorted is not None:
                    df = _extract_features(rates_len=65)
                    if df is not None:
                        feats         = df[['ret', 'vol', 'hl_spread', 'sma_dist']].tail(1)
                        probs         = hmm_model.predict_proba(feats)[0]
                        max_prob      = float(np.max(probs))
                        current_state = int(np.argmax(probs))
                        with ui_lock:
                            ui_data["hmm_confidence"] = max_prob * 100
                            if max_prob < HMM_MIN_CONFIDENCE or current_state == hmm_sorted[1]:
                                ui_data["regime"] = "THE VOID (STAND DOWN)"
                            elif current_state == hmm_sorted[0]:
                                ui_data["regime"] = "TREND (APEX ROUTING)"
                            elif current_state == hmm_sorted[2]:
                                ui_data["regime"] = "KILL_ZONE (TRAPS ACTIVE)"

                if not self.is_position_active():
                    # VPOC Tick Budget fix: 2-hour lookback to prevent silent MT5 truncation
                    lookback_dt = datetime.now(ZoneInfo("UTC")) - timedelta(hours=2)
                    ticks = mt5.copy_ticks_from(SYMBOL, lookback_dt, 50_000, mt5.COPY_TICKS_ALL)
                    if ticks is not None and len(ticks) > 0:
                        df_t = pd.DataFrame(ticks)
                        age        = time.time() - df_t['time'].astype(float)
                        decay_rate = np.log(2) / 7200
                        weight     = np.exp(-decay_rate * age)
                        weight     = np.where(age < 3600, weight * 3.0, weight)
                        df_t['lvl']    = np.round(df_t['ask'] * 2) / 2
                        df_t['weight'] = weight
                        vpoc = df_t.groupby('lvl')['weight'].sum().idxmax()
                        self.set_target_level(vpoc)
                        with ui_lock: ui_data["magnet"] = vpoc
            except Exception as e:
                pass
            time.sleep(3 + random.uniform(-0.5, 0.5))

    def sniper_engine(self) -> None:
        while self.running:
            if self.kill_switch_engaged:
                with ui_lock: ui_data["trade_status"] = "[bold red]HALTED: SESSION LOSS CAP HIT[/bold red]"
                time.sleep(10)
                continue

            with state_lock:
                cb_until = self._circuit_breaker_until
            if time.time() < cb_until:
                with ui_lock: ui_data["trade_status"] = f"[bold red]CIRCUIT BREAKER: COOLING DOWN ({int((cb_until - time.time())/60)}m)[/bold red]"
                time.sleep(1)
                continue

            if self.is_rollover_dead_zone():
                with ui_lock: ui_data["trade_status"] = "SYSTEM HALTED: NY DEAD ZONE"
                time.sleep(60)
                continue

            # --- DYNAMIC COOLDOWN CHECK ---
            elapsed = time.time() - self.get_last_trade_time()
            with state_lock:
                active_cooldown = getattr(self, '_last_cooldown', RANGE_COOLDOWN)
            if elapsed < active_cooldown:
                cd_label = "TREND RE-ENTRY" if active_cooldown == TREND_COOLDOWN else "COOLDOWN"
                with ui_lock:
                    ui_data["trade_status"] = f"[bold yellow]{cd_label}: {int(active_cooldown - elapsed)}s[/bold yellow]"
                time.sleep(1)
                continue

            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None or tick.time_msc == self.last_tick_time:
                time.sleep(0.001)
                continue
            self.last_tick_time = tick.time_msc

            account = mt5.account_info()
            if account:
                with ui_lock:
                    ui_data["balance"] = account.balance
                    ui_data["equity"]  = account.equity

            spread = self._get_spread(tick)
            with ui_lock:
                ui_data["ask"]    = tick.ask
                ui_data["bid"]    = tick.bid
                ui_data["spread"] = spread

            if spread > MAX_SPREAD_ALLOWED:
                time.sleep(0.001)
                continue

            ofi_clear = True
            book      = mt5.market_book_get(SYMBOL)
            if book and len(book) > 0:
                bids  = sum(i.volume for i in book if i.type == mt5.BOOK_TYPE_BUY)
                asks  = sum(i.volume for i in book if i.type == mt5.BOOK_TYPE_SELL)
                total = bids + asks
                if total > 0:
                    wall_ratio    = OFI_WALL_MULTIPLIER / (OFI_WALL_MULTIPLIER + 1)
                    wall_detected = (asks / total > wall_ratio) or (bids / total > wall_ratio)
                else:
                    wall_detected = False
                with ui_lock:
                    if wall_detected:
                        ofi_clear = False
                        ui_data["ofi_status"] = "[bold red]DANGER: ORDER WALL[/bold red]"
                    else:
                        ui_data["ofi_status"] = f"[bold green]L2 CLEAR ({bids:.0f}B / {asks:.0f}A)[/bold green]"
            else:
                with ui_lock: ui_data["ofi_status"] = "[bold yellow]L1 PROXY ACTIVE[/bold yellow]"

            positions      = mt5.positions_get(symbol=SYMBOL)
            open_ane_count = len([p for p in positions if p.magic == MAGIC_NUMBER]) if positions else 0

            with ui_lock:
                if open_ane_count >= MAX_OPEN_POSITIONS:
                    ui_data["trade_status"] = "[bold cyan]MFT ENGAGED: TRADE ACTIVE[/bold cyan]"
                else:
                    ui_data["trade_status"] = "AWAITING QUANT ALIGNMENT" if book else "AWAITING ALIGNMENT"

            with ui_lock:
                regime     = ui_data["regime"]
                confidence = ui_data["hmm_confidence"]

            regime_hot = False
            if confidence >= HMM_MIN_CONFIDENCE * 100:
                if "KILL_ZONE" in regime or (TREND_OVERRIDE and "TREND" in regime):
                    regime_hot = True

            if not (regime_hot and open_ane_count < MAX_OPEN_POSITIONS and ofi_clear):
                time.sleep(0.001)
                continue

            if self.is_position_active():
                time.sleep(0.001)
                continue

            # ==========================================================
            # THE DUAL ENGINE ROUTING LOGIC
            # ==========================================================
            direction        = None
            cooldown_to_use  = RANGE_COOLDOWN
            trail_act_to_use = RANGE_TRAIL_ACT   
            tp_mult_to_use   = RANGE_TP_MULT      

            if "TREND" in regime and confidence >= HMM_MIN_CONFIDENCE * 100:
                # --- MOMENTUM RIDER ENGINE ---
                h1_dir = _get_h1_trend_direction()
                if h1_dir is not None:
                    adx = _get_adx(period=14)
                    if adx >= ADX_MIN_TREND:
                        pullback_dir = _get_m5_pullback_entry(h1_dir, tick.bid, tick.ask)
                        if pullback_dir == h1_dir:
                            direction        = pullback_dir
                            cooldown_to_use  = TREND_COOLDOWN   
                            trail_act_to_use = TREND_TRAIL_ACT  
                            tp_mult_to_use   = TREND_TP_MULT    
                            log_event(f"[MOMENTUM] ADX={adx:.1f} H1+M5+HMM aligned. Entering.")

            elif "KILL_ZONE" in regime and confidence >= HMM_MIN_CONFIDENCE * 100:
                # --- VALUE SNIPER ENGINE ---
                safe_target  = self.get_target_level()
                current_dist = min(abs(tick.ask - safe_target), abs(tick.bid - safe_target))
                if current_dist < SHALLOW_MAGNET:
                    rates_ema = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 30)
                    if rates_ema is not None and len(rates_ema) >= 20:
                        df_ema = pd.DataFrame(rates_ema)
                        ema5   = df_ema['close'].ewm(span=5, adjust=False).mean().iloc[-1]
                        ema20  = df_ema['close'].ewm(span=20, adjust=False).mean().iloc[-1]
                        
                        slope = (ema5 - ema20) / ema20
                        if abs(slope) >= MIN_M1_SLOPE:  # Filter noisy crossovers
                            if tick.ask < safe_target and ema5 > ema20:
                                direction = mt5.ORDER_TYPE_BUY
                            elif tick.bid > safe_target and ema5 < ema20:
                                direction = mt5.ORDER_TYPE_SELL

            if direction is None:
                time.sleep(0.001)
                continue
            # ==========================================================

            df = _extract_features(rates_len=65)
            if df is not None:
                last      = df.iloc[-1]
                cur_vol, cur_z, hl_spread, ret = float(last['vol']), float(last['sma_dist']), float(last['hl_spread']), float(last['ret'])
            else:
                cur_vol, cur_z, hl_spread, ret = 0.002, 0.0, 0.5, 0.0

            cur_mse = 0.025
            if self.autoencoder is not None:
                try:
                    inp = np.array([[ret, cur_vol, hl_spread, cur_z]])
                    pred    = self.autoencoder.predict(inp, verbose=0)
                    cur_mse = float(np.mean(np.square(inp - pred)))
                except:
                    cur_mse = float(abs(cur_z * 0.01))

            if self.check_blacklist(cur_vol, cur_z, cur_mse, current_dist if "KILL_ZONE" in regime else 0.0):
                with ui_lock: ui_data["trade_status"] = "[bold magenta]BLACKLIST MATCH — SKIPPED[/bold magenta]"
                time.sleep(0.001)
                continue

            if self.risk_shield is not None:
                try:
                    is_toxic = self.risk_shield.predict([[cur_vol, cur_z, cur_mse, current_dist if "KILL_ZONE" in regime else 0.0]])[0]
                    if is_toxic == -1:
                        with ui_lock: ui_data["trade_status"] = "[bold red]RISK SHIELD: TOXIC CLUSTER BLOCKED[/bold red]"
                        time.sleep(0.001)
                        continue
                except Exception as e:
                    log_event(f"[RISK SHIELD] Inference error: {e}. Trade skipped.")
                    time.sleep(0.001)
                    continue

            if not trade_exec_lock.acquire(blocking=False):
                time.sleep(0.001)
                continue

            try:
                positions = mt5.positions_get(symbol=SYMBOL)
                if positions and len([p for p in positions if p.magic == MAGIC_NUMBER]) >= MAX_OPEN_POSITIONS:
                    continue

                self.set_position_active(True)
                
                with ui_lock:
                    lot_size = float(ui_data["current_lot"])

                current_atr = _calculate_live_atr(period=14)
                catastrophe_dist = current_atr * 3.0  
                soft_trail_dist  = current_atr * 1.5  

                price = tick.ask if direction == mt5.ORDER_TYPE_BUY else tick.bid
                
                if direction == mt5.ORDER_TYPE_BUY:
                    hard_sl = price - catastrophe_dist
                    hard_tp = price + (current_atr * tp_mult_to_use)
                else:
                    hard_sl = price + catastrophe_dist
                    hard_tp = price - (current_atr * tp_mult_to_use)

                log_event(f"Executing {'BUY' if direction == mt5.ORDER_TYPE_BUY else 'SELL'} | Vol: {lot_size} | ATR: {current_atr:.2f}")

                request = {
                    "action":       mt5.TRADE_ACTION_DEAL,
                    "symbol":       SYMBOL,
                    "volume":       lot_size,
                    "type":         direction,
                    "price":        price,
                    "sl":           hard_sl, 
                    "deviation":    10,
                    "magic":        MAGIC_NUMBER,
                    "comment":      "ANE_V18_PRO",
                    "type_time":    mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }
                
                # Fix API Ghost rejection: Conditionally include TP
                if hard_tp != 0.0:
                    request["tp"] = round(hard_tp, 5)

                Thread(target=self.async_executor, args=(request, price, cur_vol, cur_z, cur_mse, current_dist, soft_trail_dist, hard_tp, trail_act_to_use, cooldown_to_use), daemon=True).start()
            except Exception as e:
                self.set_position_active(False)
            finally:
                trade_exec_lock.release()

            time.sleep(0.001)

def generate_dashboard() -> Layout:
    with ui_lock:
        data          = ui_data.copy()
        data["logs"]  = list(ui_data["logs"])

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="upper",  size=14),
        Layout(name="lower",  size=14),
    )
    layout["upper"].split_row(Layout(name="account"), Layout(name="radar"))
    layout["lower"].split_row(Layout(name="trade"),   Layout(name="logs"))

    layout["header"].update(
        Panel(Text("ANE V18: PRO EDITION", justify="center", style="bold cyan"), border_style="cyan")
    )

    acct = Table.grid(padding=1)
    acct.add_column(style="cyan",       justify="left")
    acct.add_column(style="bold white", justify="right")
    acct.add_row("Execution Node:", "Equinix LD4 Sync")
    acct.add_row("Live Balance:",   f"${data['balance']:,.2f}")
    acct.add_row("Live Equity:",    f"${data['equity']:,.2f}")
    acct.add_row("", "")
    pnl_color = "bold green" if data["session_pnl"] >= 0 else "bold red"
    acct.add_row(f"Session Net PnL (Max -${MAX_SESSION_LOSS}):", f"[{pnl_color}]${data['session_pnl']:,.2f}[/{pnl_color}]")
    acct.add_row("Kill-Switch:", data["kill_switch"])
    layout["account"].update(Panel(acct, title="[ Capital Guard & Risk Limit ]", border_style="cyan"))

    radar_style = "bold yellow" if "VOID" in data["regime"] else "bold green"
    radar = Table.grid(padding=1)
    radar.add_column(style="magenta",   justify="left")
    radar.add_column(style=radar_style, justify="right")
    radar.add_row("Tri-State Router:", data["regime"])
    conf_color = "bold green" if data["hmm_confidence"] >= 80 else "bold yellow"
    radar.add_row("HMM Confidence:",   f"[{conf_color}]{data['hmm_confidence']:.1f}%[/{conf_color}]")
    radar.add_row("L2 Order Flow:",    data["ofi_status"])
    radar.add_row("Kinetic Magnet:",   f"{data['magnet']:.2f}")
    spread_color = "bold red" if data["spread"] > MAX_SPREAD_ALLOWED else "bold green"
    radar.add_row("Spread:",           f"[{spread_color}]{data['spread']:.2f}pts[/{spread_color}]")
    radar.add_row("Ask / Bid:",        f"{data['ask']:.2f} / {data['bid']:.2f}")
    layout["radar"].update(Panel(radar, title="[ Tri-State Master Router ]", border_style="magenta"))

    trade = Table.grid(padding=1)
    trade.add_column(style="yellow",     justify="left")
    trade.add_column(style="bold white", justify="right")
    trade.add_row("Agent Status:", data["trade_status"])
    sl_disp = f"{data['stealth_sl']:.2f}" if isinstance(data["stealth_sl"], float) else data["stealth_sl"]
    trade.add_row("Wave Rider Trail:", sl_disp)
    trade.add_row("Volume Fixed To:",  f"{data['current_lot']} Lots")
    trade.add_row("", "")
    trade.add_row("Max Risk Exposure:", f"[bold red]-${data['proj_risk']:,.2f}[/bold red]")
    layout["trade"].update(Panel(trade, title="[ Asynchronous Execution ]", border_style="yellow"))

    layout["logs"].update(Panel("\n".join(data["logs"]), title="[ Quantum Event Ledger ]", border_style="green"))
    return layout

if __name__ == "__main__":
    engine  = AurumPredator()
    console = Console()

    if engine.running:
        t1 = Thread(target=engine.overwatch_engine, daemon=True)
        t2 = Thread(target=engine.sniper_engine,    daemon=True)
        t1.start()
        t2.start()

        try:
            with Live(generate_dashboard(), refresh_per_second=4, screen=True) as live:
                while True:
                    live.update(generate_dashboard())
                    time.sleep(0.25)
        except KeyboardInterrupt:
            log_event("[SYSTEM] Shutdown signal received. Closing open trades...")
            engine.running = False
            time.sleep(2.5)
            mt5.market_book_release(SYMBOL)
            mt5.shutdown()
            console.print("\n[SYSTEM] L2 severed. Engine safely terminated.", style="bold red")