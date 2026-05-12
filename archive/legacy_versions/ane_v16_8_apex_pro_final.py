import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import random
import sqlite3
import math
from threading import Thread, Lock
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Final, Optional, Tuple
from hmmlearn.hmm import GaussianHMM
from tensorflow.keras.models import load_model
from dotenv import load_dotenv

from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.console import Console
from rich.text import Text

# =====================================================================
# [ MASTER CONFIGURATION: APEX PRO CORE (v16.8) ]
# =====================================================================
LOT_MODE:             Final[str]   = "FIXED"
MANUAL_FIXED_LOT:     Final[float] = 0.01

STEALTH_SL_DISTANCE:  Final[float] = 4.00     # pts — soft SL distance from open price
TRAIL_ACTIVATION:     Final[float] = 1.50     # pts — profit before trailing SL activates
TIGHT_TRAIL_DIST:     Final[float] = 0.50     # pts — trail distance once activated
POST_TRADE_COOLDOWN:  Final[int]   = 127      # seconds — lockout after a trade closes

MAX_DAILY_LOSS:       Final[float] = 90.00    # USD — kill-switch threshold
TREND_OVERRIDE:       Final[bool]  = True     # allow TREND regime to trade (not just KILL_ZONE)
MAX_OPEN_POSITIONS:   Final[int]   = 1        # max simultaneous ANE trades
SHALLOW_MAGNET:       Final[float] = 5.00     # pts — default distance to magnet for entry
MAX_SPREAD_ALLOWED:   Final[float] = 3.00     # pts — reject entry if spread exceeds this

OFI_WALL_MULTIPLIER:  Final[float] = 5.0      # order-book imbalance ratio to detect a wall

HMM_RETRAIN_SECS:     Final[int]   = 3600     # retrain HMM every hour
HMM_MIN_CONFIDENCE:   Final[float] = 0.60     # minimum probability for a clean regime read
CLOSE_MAX_RETRIES:    Final[int]   = 5        # attempts to close a position before giving up
CLOSE_RETRY_DELAY:    Final[float] = 0.5      # seconds between close retries

MAGIC_NUMBER:         Final[int]   = 777
SYMBOL:               Final[str]   = "XAUUSD"

# Scaling weights for blacklist Euclidean distance
_BL_VOL_SCALE:        Final[float] = 1000.0
_BL_MSE_SCALE:        Final[float] = 100.0
_BL_DISTANCE_THRESH:  Final[float] = 0.5
# =====================================================================

# ── Locks ─────────────────────────────────────────────────────────────
mt5_lock        = Lock()   # guards MetaTrader5 bridge calls
ui_lock         = Lock()   # guards ui_data dict
db_lock         = Lock()   # guards SQLite writes
state_lock      = Lock()   # guards shared bot state
hmm_lock        = Lock()   # guards HMM model snapshot
trade_exec_lock = Lock()   # prevents simultaneous order submissions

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
    "daily_pnl":      0.0,
    "kill_switch":    "ARMED (SAFE)",
    "contract_size":  100.0,
    "logs":           ["[SYSTEM] ANE v16.8 Apex Pro Booted."],
}

def log_event(message: str) -> None:
    time_str = datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S")
    with ui_lock:
        ui_data["logs"].append(f"[NY {time_str}] {message}")
        if len(ui_data["logs"]) > 8:
            ui_data["logs"].pop(0)

def _load_and_validate_env() -> Tuple[int, str, str]:
    load_dotenv()
    login_raw  = os.getenv("MT5_LOGIN")
    password   = os.getenv("MT5_PASSWORD")
    server     = os.getenv("MT5_SERVER")
    missing = [k for k, v in
               [("MT5_LOGIN", login_raw), ("MT5_PASSWORD", password), ("MT5_SERVER", server)]
               if not v]
    if missing:
        raise EnvironmentError(
            f"[CRITICAL] Missing environment variable(s): {', '.join(missing)}. "
            f"Please check your .env file."
        )
    try:
        login = int(login_raw)
    except ValueError:
        raise EnvironmentError(f"[CRITICAL] MT5_LOGIN must be an integer, got: {login_raw!r}")
    return login, password, server

def _init_db() -> None:
    conn = sqlite3.connect("Loss_Ledger.db", timeout=10)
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
    conn = sqlite3.connect("Loss_Ledger.db", timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def _extract_features(rates_len: int = 65) -> Optional[pd.DataFrame]:
    with mt5_lock:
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

# ─────────────────────────────────────────────────────────────────────
# Main engine
# ─────────────────────────────────────────────────────────────────────
class AurumPredator:

    def __init__(self) -> None:
        try:
            mt5_login, mt5_password, mt5_server = _load_and_validate_env()
        except EnvironmentError as e:
            log_event(str(e))
            self.running = False
            return

        self.running              = True
        self._kill_switch_engaged = False
        self._target_level        = 0.0
        self._last_trade_close_t  = 0.0
        self._position_active     = False
        self.last_tick_time       = 0

        self._hmm_model           = None
        self._hmm_sorted_idx      = None
        self.last_hmm_train       = 0.0

        self._blacklist_cache       : list = []
        self._blacklist_refresh_t   = 0.0
        self._BLACKLIST_TTL         = 60.0

        self._ae_error_logged_lock  = Lock()
        self._ae_error_logged       = False

        _init_db()

        log_event("Initializing Deep Autoencoder...")
        try:
            self.autoencoder        = load_model("ANE_Liquidity_Hunter.keras")
            self.ae_input_features  = self.autoencoder.input_shape[-1]
            log_event(f"Autoencoder loaded. Expected features: {self.ae_input_features}")
        except Exception as e:
            log_event(f"[WARN] Autoencoder load failed: {e}. Math proxy active.")
            self.autoencoder       = None
            self.ae_input_features = 0

        with mt5_lock:
            init_success = mt5.initialize(login=mt5_login, password=mt5_password, server=mt5_server)
            
        if not init_success:
            log_event("[CRITICAL] MT5 Connection Failed.")
            self.running = False
            return
            
        with mt5_lock:
            sym_sel = mt5.symbol_select(SYMBOL, True)
            if not sym_sel:
                err = mt5.last_error()
                
        if not sym_sel:
            log_event(f"[CRITICAL] Could not select symbol {SYMBOL}: {err}")
            self.running = False
            return

        log_event("Broker Bridge Secured. Apex Vectoring Active.")
        
        # ── Recovery Protocol: Catch Orphan Trades ──
        with mt5_lock:
            positions = mt5.positions_get(symbol=SYMBOL)
            
        if positions:
            for p in positions:
                if p.magic == MAGIC_NUMBER:
                    log_event(f"[RECOVERY] Found orphan ticket {p.ticket}. Attaching Stealth Manager.")
                    self.set_position_active(True)
                    Thread(
                        target=self.threaded_stealth_manager,
                        args=(p.ticket, p.ticket, p.volume, p.price_open, p.type, 0.0, 0.0, 0.0, 0.0),
                        daemon=True
                    ).start()

        with mt5_lock:
            sym_info = mt5.symbol_info(SYMBOL)
            
        if sym_info:
            with ui_lock:
                ui_data["contract_size"] = sym_info.trade_contract_size

        self._update_financial_metrics()
        self._audit_daily_pnl()

        with mt5_lock:
            book_add = mt5.market_book_add(SYMBOL)
            
        if book_add:
            log_event("L2 Order Book Stream Requested.")
        else:
            log_event("[WARNING] L2 Access Denied. L1 Proxy Active.")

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

    def get_hmm_snapshot(self):
        with hmm_lock:
            return self._hmm_model, self._hmm_sorted_idx

    def set_hmm_snapshot(self, model, sorted_idx) -> None:
        with hmm_lock:
            self._hmm_model      = model
            self._hmm_sorted_idx = sorted_idx

    def _ensure_mt5_connected(self) -> bool:
        with mt5_lock:
            term_info = mt5.terminal_info()
            
        if term_info is not None:
            return True
            
        log_event("[RECONNECT] MT5 disconnected. Attempting reconnect...")
        try:
            login, password, server = _load_and_validate_env()
        except EnvironmentError:
            return False
            
        with mt5_lock:
            success = mt5.initialize(login=login, password=password, server=server)
            
        if success:
            log_event("[RECONNECT] MT5 link restored.")
        else:
            log_event("[RECONNECT] Reconnect failed. Will retry next cycle.")
        return success

    def train_hmm(self) -> None:
        try:
            df = _extract_features(rates_len=1000)
            if df is None or len(df) < 100:
                log_event("[WARN] Insufficient data for HMM training.")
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
            log_event(f"[ERROR] HMM Training Failed: {e}")

    def _update_financial_metrics(self) -> None:
        with ui_lock:
            ui_data["current_lot"] = MANUAL_FIXED_LOT
            ui_data["proj_risk"]   = (
                MANUAL_FIXED_LOT * STEALTH_SL_DISTANCE * ui_data["contract_size"]
            )

    def _audit_daily_pnl(self) -> None:
        time.sleep(0.2)
        
        ny_tz = ZoneInfo("America/New_York")
        ny_now = datetime.now(ny_tz)
        today_start = datetime(ny_now.year, ny_now.month, ny_now.day, tzinfo=ny_tz)
        end_time = today_start + timedelta(days=1)
        
        with mt5_lock:
            deals = mt5.history_deals_get(today_start, end_time)
            if deals is None:
                err = mt5.last_error()
                
        if deals is None:
            log_event(f"[WARN] Daily PnL audit failed: {err}")
            return  # Fail closed. Do not reset kill-switch state.
            
        daily_total = 0.0
        for d in deals:
            if d.magic == MAGIC_NUMBER and d.symbol == SYMBOL:
                daily_total += d.profit + d.commission + d.swap

        engaged = daily_total <= -MAX_DAILY_LOSS
        self.kill_switch_engaged = engaged

        with ui_lock:
            ui_data["daily_pnl"]   = daily_total
            ui_data["kill_switch"] = (
                f"[bold red]HALTED: LOSS CAP (-${abs(daily_total):.2f})[/bold red]"
                if engaged else
                "[bold green]ARMED (SAFE)[/bold green]"
            )

    @staticmethod
    def is_rollover_dead_zone() -> bool:
        now = datetime.now(ZoneInfo("America/New_York"))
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
            rows = conn.execute(
                "SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades"
            ).fetchall()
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
            if distance < _BL_DISTANCE_THRESH:
                return True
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
            with mt5_lock:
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
                "comment":      "ANE_V16.8_CLOSE",
                "type_time":    mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            with mt5_lock:
                result = mt5.order_send(request)
                
            if result is None:
                log_event(f"[CLOSE] Attempt {attempt}: API returned None.")
            elif result.retcode == mt5.TRADE_RETCODE_DONE:
                log_event(f"[CLOSE] Ticket {ticket} closed on attempt {attempt}.")
                return True
            else:
                log_event(f"[CLOSE] Attempt {attempt} failed. Retcode {result.retcode}: {result.comment}")
            time.sleep(CLOSE_RETRY_DELAY)

        log_event(f"[CLOSE] CRITICAL: Could not close ticket {ticket} after {CLOSE_MAX_RETRIES} attempts.")
        return False

    def async_executor(self, request: dict, price: float, vol: float, z: float, mse: float, dist: float) -> None:
        send_time = time.time()
        
        try:
            with mt5_lock:
                result = mt5.order_send(request)
                if result is None:
                    err = mt5.last_error()
        except Exception as e:
            log_event(f"[API ERROR] order_send exception: {e}")
            self.set_position_active(False)
            return

        latency = (time.time() - send_time) * 1000

        if result is None:
            log_event(f"[API ERROR] order_send returned None: {err}")
            self.set_position_active(False)
            return

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            slippage = abs(result.price - price)
            lat_str  = f"[bold red]{latency:.0f}ms[/bold red]" if latency > 2000 else f"{latency:.0f}ms"
            log_event(f">>> TKT {result.order} | Lat: {lat_str} | Slip: {slippage:.2f}pts")

            pos_ticket = self._resolve_position_ticket(result.order, request["type"])

            Thread(
                target=self.threaded_stealth_manager,
                args=(pos_ticket, result.order, request["volume"], result.price, request["type"], vol, z, mse, dist),
                daemon=True
            ).start()
        else:
            log_event(f"[API ERROR] Retcode {result.retcode}: {result.comment}")
            self.set_position_active(False)

    def _resolve_position_ticket(self, order_ticket: int, trade_type: int) -> int:
        for _ in range(20):
            with mt5_lock:
                positions = mt5.positions_get(symbol=SYMBOL)
                
            if positions:
                for p in positions:
                    if p.magic == MAGIC_NUMBER:
                        if hasattr(p, 'identifier') and p.identifier == order_ticket:
                            return p.ticket
                for p in positions:
                    if p.magic == MAGIC_NUMBER and p.type == trade_type:
                        return p.ticket
            time.sleep(0.05)
        log_event("[WARN] Could not resolve position ticket; falling back to order ticket.")
        return order_ticket

    def threaded_stealth_manager(self, pos_ticket, order_ticket, volume, open_price, trade_type, vol, z, mse, dist) -> None:
        trade_active  = True
        profit_locked = False

        if trade_type == mt5.ORDER_TYPE_BUY:
            commission_offset = open_price + 0.25
            stealth_sl        = open_price - STEALTH_SL_DISTANCE
            extreme_price     = open_price
        else:
            commission_offset = open_price - 0.25
            stealth_sl        = open_price + STEALTH_SL_DISTANCE
            extreme_price     = open_price

        try:
            while trade_active:
                if not self.running:
                    log_event(f"[SHUTDOWN] Force-closing ticket {pos_ticket}.")
                    close_type = mt5.ORDER_TYPE_SELL if trade_type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
                    self.close_position_with_retry(pos_ticket, volume, close_type)
                    break

                with mt5_lock:
                    positions = mt5.positions_get(symbol=SYMBOL)
                    
                active_tickets = {p.ticket for p in positions} if positions else set()
                if pos_ticket not in active_tickets:
                    log_event(f"[STEALTH] Position {pos_ticket} gone externally. Auditing.")
                    self._audit_daily_pnl()
                    break

                with mt5_lock:
                    tick = mt5.symbol_info_tick(SYMBOL)
                    
                if tick is None:
                    time.sleep(0.05)
                    continue

                with ui_lock:
                    ui_data["stealth_sl"] = stealth_sl

                if trade_type == mt5.ORDER_TYPE_BUY:
                    profit_dist = tick.bid - open_price
                    if profit_dist >= TRAIL_ACTIVATION:
                        if not profit_locked:
                            log_event("[STEALTH] Secured. Shadowing Bull Trend.")
                            profit_locked = True
                        new_sl = max(tick.bid - TIGHT_TRAIL_DIST, commission_offset)
                    else:
                        if tick.bid > extreme_price:
                            extreme_price = tick.bid
                        new_sl = extreme_price - STEALTH_SL_DISTANCE

                    if new_sl > stealth_sl:
                        stealth_sl   = new_sl
                    sl_hit       = tick.bid <= stealth_sl
                    close_type   = mt5.ORDER_TYPE_SELL
                    locked_alpha = stealth_sl >= commission_offset
                else:
                    profit_dist = open_price - tick.ask
                    if profit_dist >= TRAIL_ACTIVATION:
                        if not profit_locked:
                            log_event("[STEALTH] Secured. Shadowing Bear Trend.")
                            profit_locked = True
                        new_sl = min(tick.ask + TIGHT_TRAIL_DIST, commission_offset)
                    else:
                        if tick.ask < extreme_price:
                            extreme_price = tick.ask
                        new_sl = extreme_price + STEALTH_SL_DISTANCE

                    if new_sl < stealth_sl:
                        stealth_sl   = new_sl
                    sl_hit       = tick.ask >= stealth_sl
                    close_type   = mt5.ORDER_TYPE_BUY
                    locked_alpha = stealth_sl <= commission_offset

                if sl_hit:
                    closed = self.close_position_with_retry(pos_ticket, volume, close_type)
                    if closed:
                        if locked_alpha:
                            log_event(f"[STEALTH] Alpha Locked at {stealth_sl:.2f}")
                        else:
                            log_event("[STEALTH] SL Hit. Logging to Loss Ledger.")
                            if vol > 0: 
                                self._log_loss_to_db(vol, z, mse, dist)
                    self._audit_daily_pnl()
                    trade_active = False

                time.sleep(0.01)

        finally:
            self.set_position_active(False)
            self.set_last_trade_time(time.time())
            with ui_lock:
                ui_data["stealth_sl"] = "-"

    def overwatch_engine(self) -> None:
        self.train_hmm()

        while self.running:
            try:
                if not self._ensure_mt5_connected():
                    time.sleep(5)
                    continue

                with mt5_lock:
                    account = mt5.account_info()
                    
                if account:
                    with ui_lock:
                        ui_data["balance"] = account.balance
                        ui_data["equity"]  = account.equity
                    self._update_financial_metrics()
                    self._audit_daily_pnl()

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
                    from_dt = datetime.now(ZoneInfo("UTC")) - timedelta(hours=4)
                    to_dt = datetime.now(ZoneInfo("UTC"))

                    with mt5_lock:
                        ticks = mt5.copy_ticks_range(SYMBOL, from_dt, to_dt, mt5.COPY_TICKS_ALL)

                    if ticks is not None and len(ticks) > 0:
                        df_t = pd.DataFrame(ticks)
                        df_t = df_t[(df_t["bid"] > 0) & (df_t["ask"] > 0)]
                        if not df_t.empty:
                            df_t["mid"] = (df_t["bid"] + df_t["ask"]) / 2
                            age = time.time() - df_t["time"].astype(float)
                            decay_rate = np.log(2) / 7200
                            weight = np.exp(-decay_rate * age)
                            weight = np.where(age < 3600, weight * 3.0, weight)

                            df_t["lvl"] = np.round(df_t["mid"] * 2) / 2
                            df_t["weight"] = weight

                            vpoc = df_t.groupby("lvl")["weight"].sum().idxmax()
                            self.set_target_level(float(vpoc))
                            
                            with mt5_lock:
                                live = mt5.symbol_info_tick(SYMBOL)
                                
                            with ui_lock:
                                ui_data["magnet"] = float(vpoc)
                            if live:
                                gap = abs(live.ask - vpoc)
                                log_event(f"[RADAR] VPOC Magnet: {vpoc:.2f} | Gap: {gap:.2f} pts")
                    else:
                        log_event("[WARN] No tick data for magnet calculation.")

            except Exception as e:
                log_event(f"[OVERWATCH ERROR] {type(e).__name__}: {e}")

            time.sleep(3 + random.uniform(-0.5, 0.5))

    def sniper_engine(self) -> None:
        while self.running:
            if self.kill_switch_engaged:
                with ui_lock:
                    ui_data["trade_status"] = "[bold red]HALTED: DAILY LOSS CAP HIT[/bold red]"
                time.sleep(10)
                continue

            if self.is_rollover_dead_zone():
                with ui_lock:
                    ui_data["trade_status"] = "SYSTEM HALTED: NY DEAD ZONE"
                time.sleep(60)
                continue

            elapsed = time.time() - self.get_last_trade_time()
            if elapsed < POST_TRADE_COOLDOWN:
                remaining = int(POST_TRADE_COOLDOWN - elapsed)
                with ui_lock:
                    ui_data["trade_status"] = f"[bold yellow]COOLDOWN: {remaining}s[/bold yellow]"
                time.sleep(1)
                continue

            with mt5_lock:
                tick = mt5.symbol_info_tick(SYMBOL)
                
            if tick is None:
                time.sleep(0.001)
                continue

            if tick.time_msc == self.last_tick_time:
                time.sleep(0.001)
                continue
            self.last_tick_time = tick.time_msc

            spread = self._get_spread(tick)
            with ui_lock:
                ui_data["ask"]    = tick.ask
                ui_data["bid"]    = tick.bid
                ui_data["spread"] = spread

            if spread > MAX_SPREAD_ALLOWED:
                with ui_lock:
                    ui_data["trade_status"] = f"[bold yellow]SPREAD TOO WIDE ({spread:.2f}pts)[/bold yellow]"
                time.sleep(0.001)
                continue

            ofi_clear = True
            with mt5_lock:
                book = mt5.market_book_get(SYMBOL)
                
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
                with ui_lock:
                    ui_data["ofi_status"] = "[bold yellow]L1 PROXY ACTIVE[/bold yellow]"

            with mt5_lock:
                positions = mt5.positions_get(symbol=SYMBOL)
                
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
                if "KILL_ZONE" in regime:
                    regime_hot = True
                elif TREND_OVERRIDE and "TREND" in regime:
                    regime_hot = True

            if not (regime_hot and open_ane_count < MAX_OPEN_POSITIONS and ofi_clear):
                time.sleep(0.001)
                continue

            if self.is_position_active():
                time.sleep(0.001)
                continue

            safe_target  = self.get_target_level()
            dist_to_ask  = abs(tick.ask - safe_target)
            dist_to_bid  = abs(tick.bid - safe_target)
            current_dist = min(dist_to_ask, dist_to_bid)

            if current_dist >= SHALLOW_MAGNET:
                time.sleep(0.001)
                continue

            df = _extract_features(rates_len=65)
            if df is not None:
                last      = df.iloc[-1]
                cur_vol   = float(last['vol'])
                cur_z     = float(last['sma_dist'])
                hl_spread = float(last['hl_spread'])
                ret       = float(last['ret'])
            else:
                cur_vol, cur_z, hl_spread, ret = 0.002, 0.0, 0.5, 0.0

            cur_mse = 0.025
            if self.autoencoder is not None:
                try:
                    inp = np.array([[ret, cur_vol, hl_spread, cur_z]])
                    if inp.shape[1] != self.ae_input_features:
                        raise ValueError(f"shape mismatch: got {inp.shape[1]}, expected {self.ae_input_features}")
                    pred    = self.autoencoder.predict(inp, verbose=0)
                    cur_mse = float(np.mean(np.square(inp - pred)))
                    with self._ae_error_logged_lock:
                        self._ae_error_logged = False
                except Exception as e:
                    with self._ae_error_logged_lock:
                        if not self._ae_error_logged:
                            log_event(f"[WARN] AE Error: {e}. Math proxy active.")
                            self._ae_error_logged = True
                    cur_mse = float(abs(cur_z * 0.01))

            if self.check_blacklist(cur_vol, cur_z, cur_mse, current_dist):
                with ui_lock:
                    ui_data["trade_status"] = "[bold magenta]BLACKLIST MATCH — SKIPPED[/bold magenta]"
                time.sleep(0.001)
                continue

            if not trade_exec_lock.acquire(blocking=False):
                log_event("[EXEC] Lock held — skipping duplicate.")
                time.sleep(0.001)
                continue

            try:
                with mt5_lock:
                    positions = mt5.positions_get(symbol=SYMBOL)
                if positions and len([p for p in positions if p.magic == MAGIC_NUMBER]) >= MAX_OPEN_POSITIONS:
                    continue

                self.set_position_active(True)

                if tick.ask < safe_target:
                    direction = mt5.ORDER_TYPE_BUY
                    price     = tick.ask
                    log_event("Executing BUY (Price Below Kinetic Magnet)")
                else:
                    direction = mt5.ORDER_TYPE_SELL
                    price     = tick.bid
                    log_event("Executing SELL (Price Above Kinetic Magnet)")

                with ui_lock:
                    lot_size = float(ui_data["current_lot"])

                request = {
                    "action":       mt5.TRADE_ACTION_DEAL,
                    "symbol":       SYMBOL,
                    "volume":       lot_size,
                    "type":         direction,
                    "price":        price,
                    "deviation":    10,
                    "magic":        MAGIC_NUMBER,
                    "comment":      "ANE_V16.8_MFT",
                    "type_time":    mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }

                Thread(
                    target=self.async_executor,
                    args=(request, price, cur_vol, cur_z, cur_mse, current_dist),
                    daemon=True
                ).start()

            except Exception as e:
                log_event(f"[EXEC ERROR] {e}")
                self.set_position_active(False)
            finally:
                trade_exec_lock.release()

            time.sleep(0.001)

# ─────────────────────────────────────────────────────────────────────
# Dashboard renderer
# ─────────────────────────────────────────────────────────────────────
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
        Panel(
            Text("ANE v16.8: APEX PRO FINAL", justify="center", style="bold cyan"),
            border_style="cyan",
        )
    )

    acct = Table.grid(padding=1)
    acct.add_column(style="cyan",       justify="left")
    acct.add_column(style="bold white", justify="right")
    acct.add_row("Execution Node:", "Equinix LD4 Sync")
    acct.add_row("Live Balance:",   f"${data['balance']:,.2f}")
    acct.add_row("Live Equity:",    f"${data['equity']:,.2f}")
    acct.add_row("", "")
    pnl_color = "bold green" if data["daily_pnl"] >= 0 else "bold red"
    acct.add_row(
        f"Daily Net PnL (Max -${MAX_DAILY_LOSS}):",
        f"[{pnl_color}]${data['daily_pnl']:,.2f}[/{pnl_color}]",
    )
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

    layout["logs"].update(
        Panel("\n".join(data["logs"]), title="[ Quantum Event Ledger ]", border_style="green")
    )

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
            with mt5_lock:
                mt5.market_book_release(SYMBOL)
                mt5.shutdown()
            console.print("\n[SYSTEM] L2 severed. Engine safely terminated.", style="bold red")
