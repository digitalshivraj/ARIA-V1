import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
import sqlite3
import math
from threading import Thread, Lock, Event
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
# [ MASTER CONFIGURATION: APEX PRO CORE (v16.8) ]
# =====================================================================
LOT_MODE             = "FIXED"
MANUAL_FIXED_LOT     = 0.01

STEALTH_SL_DISTANCE  = 4.00     # pts — soft SL distance from open price
TRAIL_ACTIVATION     = 3.00     # pts — profit before trailing SL activates
TIGHT_TRAIL_DIST     = 2.00     # pts — trail distance once activated
POST_TRADE_COOLDOWN  = 127      # seconds — lockout after a trade closes

MAX_DAILY_LOSS       = 50.00    # USD — kill-switch threshold
TREND_OVERRIDE       = True     # allow TREND regime to trade (not just KILL_ZONE)
MAX_OPEN_POSITIONS   = 1        # max simultaneous ANE trades
SHALLOW_MAGNET       = 1.50     # pts — default distance to magnet for entry
MAX_SPREAD_ALLOWED   = 3.00     # pts — reject entry if spread exceeds this

OFI_WALL_MULTIPLIER  = 5.0      # order-book imbalance ratio to detect a wall

HMM_RETRAIN_SECS     = 3600     # retrain HMM every hour
HMM_MIN_CONFIDENCE   = 0.80     # minimum probability for a clean regime read
CLOSE_MAX_RETRIES    = 5        # attempts to close a position before giving up
CLOSE_RETRY_DELAY    = 0.5      # seconds between close retries

MAGIC_NUMBER         = 777
SYMBOL               = "XAUUSD"
# =====================================================================

# ── Locks ─────────────────────────────────────────────────────────────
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


# ─────────────────────────────────────────────────────────────────────
# Logging helper
# ─────────────────────────────────────────────────────────────────────
def log_event(message: str) -> None:
    time_str = datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S")
    with ui_lock:
        ui_data["logs"].append(f"[NY {time_str}] {message}")
        if len(ui_data["logs"]) > 8:
            ui_data["logs"].pop(0)


# ─────────────────────────────────────────────────────────────────────
# Database helpers  (WAL mode + single persistent write connection)
# ─────────────────────────────────────────────────────────────────────
def get_db_connection() -> sqlite3.Connection:
    """Open a thread-local read connection (or the persistent write one)."""
    conn = sqlite3.connect("Loss_Ledger.db", timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute('''CREATE TABLE IF NOT EXISTS failed_trades
        (id INTEGER PRIMARY KEY AUTOINCREMENT,
         timestamp       TEXT,
         volatility      REAL,
         z_score         REAL,
         mse_error       REAL,
         magnet_distance REAL)''')
    conn.commit()
    return conn


# ─────────────────────────────────────────────────────────────────────
# Main engine
# ─────────────────────────────────────────────────────────────────────
class AurumPredator:

    def __init__(self):
        load_dotenv()
        self.running              = True
        self._kill_switch_engaged = False   

        self._target_level        = 0.0
        self._last_trade_close_t  = 0.0
        self._position_active     = False   
        self.last_tick_time       = 0

        self._hmm_model      = None
        self._hmm_sorted_idx = None
        self.last_hmm_train  = 0.0

        # Cached blacklist (refreshed every 60 s to avoid per-tick DB reads)
        self._blacklist_cache       = []
        self._blacklist_refresh_t   = 0.0
        self._BLACKLIST_TTL         = 60.0

        self._ae_error_logged_lock  = Lock()   
        self._ae_error_logged       = False

        log_event("Initializing Deep Autoencoder...")
        try:
            self.autoencoder     = load_model("ANE_Liquidity_Hunter.keras")
            self.ae_input_features = self.autoencoder.input_shape[-1]
            log_event(f"Autoencoder loaded. Expected features: {self.ae_input_features}")
        except Exception as e:
            log_event(f"[WARN] Autoencoder load failed: {e}. Math proxy active.")
            self.autoencoder      = None
            self.ae_input_features = 0

        if not mt5.initialize(
            login    = int(os.getenv("MT5_LOGIN")),
            password = os.getenv("MT5_PASSWORD"),
            server   = os.getenv("MT5_SERVER"),
        ):
            log_event("[CRITICAL] MT5 Connection Failed.")
            self.running = False
            return

        log_event("Broker Bridge Secured. Apex Vectoring Active.")
        sym_info = mt5.symbol_info(SYMBOL)
        if sym_info:
            with ui_lock:
                ui_data["contract_size"] = sym_info.trade_contract_size

        self._update_financial_metrics()
        self._audit_daily_pnl()

        if mt5.market_book_add(SYMBOL):
            log_event("L2 Order Book Stream Requested.")
        else:
            log_event("[WARNING] L2 Access Denied. L1 Proxy Active.")

    # ── Thread-safe properties ─────────────────────────────────────────

    @property
    def kill_switch_engaged(self) -> bool:
        with state_lock:
            return self._kill_switch_engaged

    @kill_switch_engaged.setter
    def kill_switch_engaged(self, val: bool):
        with state_lock:
            self._kill_switch_engaged = val

    def get_target_level(self) -> float:
        with state_lock:
            return self._target_level

    def set_target_level(self, val: float):
        with state_lock:
            self._target_level = val

    def get_last_trade_time(self) -> float:
        with state_lock:
            return self._last_trade_close_t

    def set_last_trade_time(self, val: float):
        with state_lock:
            self._last_trade_close_t = val

    def set_position_active(self, val: bool):
        with state_lock:
            self._position_active = val

    def is_position_active(self) -> bool:
        with state_lock:
            return self._position_active

    def get_hmm_snapshot(self):
        with hmm_lock:
            return self._hmm_model, self._hmm_sorted_idx

    def set_hmm_snapshot(self, model, sorted_idx):
        with hmm_lock:
            self._hmm_model      = model
            self._hmm_sorted_idx = sorted_idx

    # ── HMM ───────────────────────────────────────────────────────────

    def train_hmm(self):
        try:
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 1000)
            if rates is None or len(rates) < 100:
                return

            df = pd.DataFrame(rates)
            df['ret']      = np.log(df['close'] / df['close'].shift(1))
            df['vol']      = df['ret'].rolling(60).std()
            df['hl_spread'] = df['high'] - df['low']
            df['sma_dist'] = (
                (df['close'] - df['close'].rolling(60).mean())
                / (df['close'].rolling(60).std() + 1e-8)
            )
            df.dropna(inplace=True)

            feats = df[['ret', 'vol', 'hl_spread', 'sma_dist']].values
            model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100)
            model.fit(feats)

            states = model.predict(feats)
            vol_means   = [df['vol'].values[states == i].mean() for i in range(3)]
            sorted_idx  = np.argsort(vol_means)   

            self.set_hmm_snapshot(model, sorted_idx)
            self.last_hmm_train = time.time()
            log_event("HMM Regime Matrix Updated & Locked.")
        except Exception as e:
            log_event(f"[ERROR] HMM Training Failed: {e}")

    # ── Financial helpers ──────────────────────────────────────────────

    def _update_financial_metrics(self):
        with ui_lock:
            ui_data["current_lot"] = MANUAL_FIXED_LOT
            ui_data["proj_risk"]   = (
                MANUAL_FIXED_LOT * STEALTH_SL_DISTANCE * ui_data["contract_size"]
            )

    def _audit_daily_pnl(self):
        ny_now     = datetime.now(ZoneInfo("America/New_York"))
        today_start = datetime(ny_now.year, ny_now.month, ny_now.day,
                               tzinfo=ZoneInfo("America/New_York"))
        deals = mt5.history_deals_get(today_start, ny_now + timedelta(days=1))
        daily_total = 0.0
        if deals:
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

    # ── Rollover dead zone ─────────────────────────────────────────────

    @staticmethod
    def is_rollover_dead_zone() -> bool:
        now = datetime.now(ZoneInfo("America/New_York"))
        return (now.hour == 16 and now.minute >= 45) or now.hour == 17

    # ── Spread guard ──────────────────────────────────────────────────

    @staticmethod
    def _get_spread(tick) -> float:
        return round(tick.ask - tick.bid, 5)

    # ── Blacklist (cached) ─────────────────────────────────────────────

    def _refresh_blacklist_if_needed(self):
        now = time.time()
        if now - self._blacklist_refresh_t < self._BLACKLIST_TTL:
            return
        conn = get_db_connection()
        try:
            rows = conn.execute(
                "SELECT volatility, z_score, mse_error, magnet_distance "
                "FROM failed_trades"
            ).fetchall()
            self._blacklist_cache     = rows
            self._blacklist_refresh_t = now
        finally:
            conn.close()

    def check_blacklist(self, vol, z, mse, dist) -> bool:
        self._refresh_blacklist_if_needed()
        for hist_vol, hist_z, hist_mse, hist_dist in self._blacklist_cache:
            distance = math.sqrt(
                ((vol  - hist_vol)  * 1000) ** 2 +
                (z     - hist_z)            ** 2 +
                ((mse  - hist_mse)  * 100)  ** 2 +
                (dist  - hist_dist)         ** 2
            )
            if distance < 0.5:
                return True
        return False

    # ── Log loss to DB ────────────────────────────────────────────────

    def _log_loss_to_db(self, vol, z, mse, dist):
        timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
        conn = get_db_connection()
        try:
            with db_lock:
                conn.execute(
                    "INSERT INTO failed_trades "
                    "(timestamp, volatility, z_score, mse_error, magnet_distance) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (timestamp, vol, z, mse, dist)
                )
                conn.commit()
            self._blacklist_refresh_t = 0.0
        finally:
            conn.close()

    # ── Close a position with retry ────────────────────────────────────

    def close_position_with_retry(self, ticket, volume, order_type) -> bool:
        for attempt in range(1, CLOSE_MAX_RETRIES + 1):
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                time.sleep(CLOSE_RETRY_DELAY)
                continue

            price      = tick.bid if order_type == mt5.ORDER_TYPE_SELL else tick.ask
            close_type = order_type   

            request = {
                "action":      mt5.TRADE_ACTION_DEAL,
                "symbol":      SYMBOL,
                "volume":      volume,
                "type":        close_type,
                "position":    ticket,
                "price":       price,
                "deviation":   15,
                "magic":       MAGIC_NUMBER,
                "comment":     "ANE_V16.8_CLOSE",
                "type_time":   mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            result = mt5.order_send(request)
            if result is None:
                log_event(f"[CLOSE] Attempt {attempt}: API returned None.")
            elif result.retcode == mt5.TRADE_RETCODE_DONE:
                log_event(f"[CLOSE] Ticket {ticket} closed on attempt {attempt}.")
                return True
            else:
                log_event(
                    f"[CLOSE] Attempt {attempt} failed. "
                    f"Retcode {result.retcode}: {result.comment}"
                )
            time.sleep(CLOSE_RETRY_DELAY)
        log_event(f"[CLOSE] CRITICAL: Could not close ticket {ticket} after {CLOSE_MAX_RETRIES} attempts.")
        return False

    # ── Async execution callback ───────────────────────────────────────

    def async_executor(self, request, price, vol, z, mse, dist):
        send_time = time.time()
        result    = mt5.order_send(request)
        latency   = (time.time() - send_time) * 1000

        if result is None:
            log_event("[API ERROR] order_send returned None.")
            self.set_position_active(False)
            return

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            slippage = abs(result.price - price)
            lat_str  = (
                f"[bold red]{latency:.0f}ms[/bold red]"
                if latency > 2000 else f"{latency:.0f}ms"
            )
            log_event(f">>> TKT {result.order} | Lat: {lat_str} | Slip: {slippage:.2f}pts")

            pos_ticket = self._resolve_position_ticket(result.order, request["type"])

            Thread(
                target=self.threaded_stealth_manager,
                args=(pos_ticket, result.order, request["volume"],
                      result.price, request["type"], vol, z, mse, dist),
                daemon=True
            ).start()
        else:
            log_event(f"[API ERROR] Retcode {result.retcode}: {result.comment}")
            self.set_position_active(False)

    def _resolve_position_ticket(self, order_ticket: int, trade_type: int) -> int:
        for _ in range(20):
            positions = mt5.positions_get(symbol=SYMBOL)
            if positions:
                for p in positions:
                    if p.magic == MAGIC_NUMBER and p.type == trade_type:
                        return p.ticket
            time.sleep(0.05)
        log_event("[WARN] Could not resolve position ticket; falling back to order ticket.")
        return order_ticket

    # ── Stealth manager ────────────────────────────────────────────────

    def threaded_stealth_manager(self, pos_ticket, order_ticket,
                                  volume, open_price, trade_type,
                                  vol, z, mse, dist):
        trade_active   = True
        profit_locked  = False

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
                    close_type = (mt5.ORDER_TYPE_SELL
                                  if trade_type == mt5.ORDER_TYPE_BUY
                                  else mt5.ORDER_TYPE_BUY)
                    self.close_position_with_retry(pos_ticket, volume, close_type)
                    break

                positions = mt5.positions_get(symbol=SYMBOL)
                active_tickets = {p.ticket for p in positions} if positions else set()
                if pos_ticket not in active_tickets:
                    log_event(f"[STEALTH] Position {pos_ticket} gone externally. Auditing.")
                    self._audit_daily_pnl()
                    break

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
                        stealth_sl = new_sl
                    sl_hit      = tick.bid <= stealth_sl
                    close_price = tick.bid
                    close_type  = mt5.ORDER_TYPE_SELL
                    locked_alpha = stealth_sl >= commission_offset

                else:  # SELL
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
                        stealth_sl = new_sl
                    sl_hit      = tick.ask >= stealth_sl
                    close_price = tick.ask
                    close_type  = mt5.ORDER_TYPE_BUY
                    locked_alpha = stealth_sl <= commission_offset

                if sl_hit:
                    closed = self.close_position_with_retry(pos_ticket, volume, close_type)
                    if closed:
                        if locked_alpha:
                            log_event(f"[STEALTH] Alpha Locked at {stealth_sl:.2f}")
                        else:
                            log_event("[STEALTH] SL Hit. Logging to Loss Ledger.")
                            self._log_loss_to_db(vol, z, mse, dist)
                    self._audit_daily_pnl()
                    trade_active = False

                time.sleep(0.01)   

        finally:
            self.set_position_active(False)
            self.set_last_trade_time(time.time())
            with ui_lock:
                ui_data["stealth_sl"] = "-"

    # ── Overwatch engine (background) ─────────────────────────────────

    def overwatch_engine(self):
        self.train_hmm()

        while self.running:
            try:
                account = mt5.account_info()
                if account:
                    with ui_lock:
                        ui_data["balance"] = account.balance
                        ui_data["equity"]  = account.equity
                    self._update_financial_metrics()
                    self._audit_daily_pnl()

                if time.time() - self.last_hmm_train > HMM_RETRAIN_SECS:
                    self.train_hmm()

                # ── HMM regime classification ─────────────────────────
                hmm_model, hmm_sorted = self.get_hmm_snapshot()
                if hmm_model is not None and hmm_sorted is not None:
                    rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 65)
                    if rates is not None and len(rates) >= 60:
                        df = pd.DataFrame(rates)
                        df['ret']      = np.log(df['close'] / df['close'].shift(1))
                        df['vol']      = df['ret'].rolling(60).std()
                        df['hl_spread'] = df['high'] - df['low']
                        df['sma_dist'] = (
                            (df['close'] - df['close'].rolling(60).mean())
                            / (df['close'].rolling(60).std() + 1e-8)
                        )
                        df.dropna(inplace=True)
                        if not df.empty:
                            feats = df[['ret', 'vol', 'hl_spread', 'sma_dist']].tail(1)
                            probs = hmm_model.predict_proba(feats)[0]
                            max_prob     = float(np.max(probs))
                            current_state = int(np.argmax(probs))

                            with ui_lock:
                                ui_data["hmm_confidence"] = max_prob * 100
                                if max_prob < HMM_MIN_CONFIDENCE or current_state == hmm_sorted[1]:
                                    ui_data["regime"] = "THE VOID (STAND DOWN)"
                                elif current_state == hmm_sorted[0]:
                                    ui_data["regime"] = "TREND (APEX ROUTING)"
                                elif current_state == hmm_sorted[2]:
                                    ui_data["regime"] = "KILL_ZONE (TRAPS ACTIVE)"

                # ── Kinetic decay magnet (VPOC) ───────────────────────
                if not self.is_position_active():
                    lookback_start = int(time.time()) - (4 * 3600)
                    ticks = mt5.copy_ticks_from(
                        SYMBOL, lookback_start, 50_000, mt5.COPY_TICKS_ALL
                    )
                    if ticks is not None and len(ticks) > 0:
                        df_t = pd.DataFrame(ticks)
                        age        = time.time() - df_t['time']
                        decay_rate = np.log(2) / 7200
                        weight     = np.exp(-decay_rate * age)
                        weight     = np.where(age < 3600, weight * 3.0, weight)

                        df_t['lvl']    = np.round(df_t['ask'] * 2) / 2
                        df_t['weight'] = weight

                        vpoc = df_t.groupby('lvl')['weight'].sum().idxmax()
                        self.set_target_level(vpoc)

                        live = mt5.symbol_info_tick(SYMBOL)
                        with ui_lock:
                            ui_data["magnet"] = vpoc
                        if live:
                            gap = abs(live.ask - vpoc)
                            log_event(f"[RADAR] VPOC Magnet: {vpoc:.2f} | Gap: {gap:.2f} pts")
                    else:
                        log_event("[WARN] No tick data for magnet calculation.")

            except Exception as e:
                log_event(f"[OVERWATCH ERROR] {type(e).__name__}: {e}")

            time.sleep(3)

    # ── Sniper engine (entry logic) ────────────────────────────────────

    def sniper_engine(self):
        while self.running:

            # ── Hard stops ────────────────────────────────────────────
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

            # ── Cooldown ──────────────────────────────────────────────
            elapsed = time.time() - self.get_last_trade_time()
            if elapsed < POST_TRADE_COOLDOWN:
                remaining = int(POST_TRADE_COOLDOWN - elapsed)
                with ui_lock:
                    ui_data["trade_status"] = (
                        f"[bold yellow]COOLDOWN: {remaining}s[/bold yellow]"
                    )
                time.sleep(1)
                continue

            # ── Live tick ─────────────────────────────────────────────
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
                    ui_data["trade_status"] = (
                        f"[bold yellow]SPREAD TOO WIDE ({spread:.2f}pts)[/bold yellow]"
                    )
                time.sleep(0.001)
                continue

            # ── Order-flow imbalance (OFI) ────────────────────────────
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
                        ui_data["ofi_status"] = (
                            f"[bold green]L2 CLEAR ({bids:.0f}B / {asks:.0f}A)[/bold green]"
                        )
            else:
                with ui_lock:
                    ui_data["ofi_status"] = "[bold yellow]L1 PROXY ACTIVE[/bold yellow]"

            # ── Open position count ───────────────────────────────────
            positions      = mt5.positions_get(symbol=SYMBOL)
            open_ane_count = len([p for p in positions if p.magic == MAGIC_NUMBER]) if positions else 0

            with ui_lock:
                if open_ane_count >= MAX_OPEN_POSITIONS:
                    ui_data["trade_status"] = "[bold cyan]MFT ENGAGED: TRADE ACTIVE[/bold cyan]"
                else:
                    ui_data["trade_status"] = (
                        "AWAITING QUANT ALIGNMENT" if book else "AWAITING ALIGNMENT"
                    )

            # ── Regime gate ───────────────────────────────────────────
            with ui_lock:
                regime     = ui_data["regime"]
                confidence = ui_data["hmm_confidence"]

            regime_hot = False
            if confidence >= HMM_MIN_CONFIDENCE * 100:
                if "KILL_ZONE" in regime:
                    regime_hot = True
                elif TREND_OVERRIDE and "TREND" in regime:
                    regime_hot = True

            # ── Entry check ───────────────────────────────────────────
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

            # ── Feature extraction (BUG FIXED: Requesting 65 candles instead of 60) ──
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 65)
            if rates is not None and len(rates) >= 60:
                df = pd.DataFrame(rates)
                df['ret']      = np.log(df['close'] / df['close'].shift(1))
                df['vol']      = df['ret'].rolling(60).std()
                df['hl_spread'] = df['high'] - df['low']
                df['sma_dist'] = (
                    (df['close'] - df['close'].rolling(60).mean())
                    / (df['close'].rolling(60).std() + 1e-8)
                )
                df.dropna(inplace=True)
                if not df.empty:
                    last      = df.iloc[-1]
                    cur_vol   = float(last['vol'])
                    cur_z     = float(last['sma_dist'])
                    hl_spread = float(last['hl_spread'])
                    ret       = float(last['ret'])
                else:
                    cur_vol, cur_z, hl_spread, ret = 0.002, 0.0, 0.5, 0.0
            else:
                cur_vol, cur_z, hl_spread, ret = 0.002, 0.0, 0.5, 0.0

            # ── Autoencoder anomaly score ─────────────────────────────
            cur_mse = 0.025
            if self.autoencoder is not None:
                try:
                    inp = np.array([[ret, cur_vol, hl_spread, cur_z]])
                    if inp.shape[1] != self.ae_input_features:
                        raise ValueError(
                            f"shape mismatch: got {inp.shape[1]}, "
                            f"expected {self.ae_input_features}"
                        )
                    pred    = self.autoencoder.predict(inp, verbose=0)
                    cur_mse = float(np.mean(np.square(inp - pred)))
                except Exception as e:
                    with self._ae_error_logged_lock:
                        if not self._ae_error_logged:
                            log_event(f"[WARN] AE Error: {e}. Math proxy active.")
                            self._ae_error_logged = True
                    cur_mse = float(abs(cur_z * 0.01))

            # ── Blacklist check ───────────────────────────────────────
            if self.check_blacklist(cur_vol, cur_z, cur_mse, current_dist):
                with ui_lock:
                    ui_data["trade_status"] = "[bold magenta]BLACKLIST MATCH — SKIPPED[/bold magenta]"
                time.sleep(0.001)
                continue

            # ── Acquire execution lock & submit order ─────────────────
            if not trade_exec_lock.acquire(blocking=False):
                log_event("[EXEC] Lock held — skipping duplicate.")
                time.sleep(0.001)
                continue

            try:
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
        data = ui_data.copy()
        data["logs"] = list(ui_data["logs"])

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

    # ── Account panel ─────────────────────────────────────────────────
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
    layout["account"].update(
        Panel(acct, title="[ Capital Guard & Risk Limit ]", border_style="cyan")
    )

    # ── Radar panel ───────────────────────────────────────────────────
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
    layout["radar"].update(
        Panel(radar, title="[ Tri-State Master Router ]", border_style="magenta")
    )

    # ── Trade panel ───────────────────────────────────────────────────
    trade = Table.grid(padding=1)
    trade.add_column(style="yellow",    justify="left")
    trade.add_column(style="bold white", justify="right")
    trade.add_row("Agent Status:", data["trade_status"])
    sl_disp = (
        f"{data['stealth_sl']:.2f}"
        if isinstance(data["stealth_sl"], float)
        else data["stealth_sl"]
    )
    trade.add_row("Wave Rider Trail:", sl_disp)
    trade.add_row("Volume Fixed To:",  f"{data['current_lot']} Lots")
    trade.add_row("", "")
    trade.add_row(
        "Max Risk Exposure:",
        f"[bold red]-${data['proj_risk']:,.2f}[/bold red]",
    )
    layout["trade"].update(
        Panel(trade, title="[ Asynchronous Execution ]", border_style="yellow")
    )

    # ── Log panel ─────────────────────────────────────────────────────
    layout["logs"].update(
        Panel(
            "\n".join(data["logs"]),
            title="[ Quantum Event Ledger ]",
            border_style="green",
        )
    )

    return layout


# ─────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────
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
            console.print(
                "\n[SYSTEM] L2 severed. Engine safely terminated.",
                style="bold red",
            )
