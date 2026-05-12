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
# [ MASTER CONFIGURATION: APEX PRO CORE (v16.6) ]
# =====================================================================
LOT_MODE = "FIXED"
MANUAL_FIXED_LOT = 0.01

STEALTH_SL_DISTANCE = 4.00
TRAIL_ACTIVATION = 3.00
TIGHT_TRAIL_DIST = 2.00
POST_TRADE_COOLDOWN = 127

MAX_DAILY_LOSS = 50.00
TREND_OVERRIDE = True
MAX_OPEN_POSITIONS = 1
SHALLOW_MAGNET = 1.50

OFI_WALL_MULTIPLIER = 5.0
# =====================================================================

# Global Locks for Thread Safety
ui_lock = Lock()
db_lock = Lock()
state_lock = Lock()
hmm_lock = Lock()
trade_exec_lock = Lock()

ui_data = {
    "balance": 0.0,
    "equity": 0.0,
    "regime": "BOOTING MATRIX...",
    "hmm_confidence": 0.0,
    "magnet": 0.0,
    "ask": 0.0,
    "bid": 0.0,
    "ofi_status": "SCANNING L2...",
    "dynamic_dist": SHALLOW_MAGNET,
    "trade_status": "AWAITING LIQUIDITY",
    "stealth_sl": "-",
    "current_lot": MANUAL_FIXED_LOT,
    "proj_risk": 0.0,
    "daily_pnl": 0.0,
    "kill_switch": "ARMED (SAFE)",
    "contract_size": 100.0,
    "logs": ["[SYSTEM] ANE v16.6 Apex Pro Booted."]
}

def log_event(message):
    time_str = datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S")
    with ui_lock:
        ui_data["logs"].append(f"[NY {time_str}] {message}")
        if len(ui_data["logs"]) > 8:
            ui_data["logs"].pop(0)

def get_db_connection():
    conn = sqlite3.connect("Loss_Ledger.db")
    conn.execute('''CREATE TABLE IF NOT EXISTS failed_trades
        (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
         volatility REAL, z_score REAL, mse_error REAL,
         magnet_distance REAL)''')
    conn.commit()
    return conn

class AurumPredator:
    def __init__(self):
        load_dotenv()
        self.running = True
        self.kill_switch_engaged = False

        self._target_level = 0.0
        self._last_trade_close_time = 0
        self.last_tick_time = 0
        self.current_magnet_dist = SHALLOW_MAGNET

        self._hmm_model = None
        self._hmm_sorted_idx = None
        self.last_hmm_train_time = 0
        self.ae_error_logged = False

        log_event("Initializing Deep Autoencoder...")
        try:
            self.autoencoder = load_model("ANE_Liquidity_Hunter.keras")
            expected_input = self.autoencoder.input_shape[-1]
            log_event(f"Autoencoder loaded. Expected input features: {expected_input}")
            self.ae_input_features = expected_input
        except Exception as e:
            log_event(f"[WARN] Autoencoder load failed: {e}. Math Proxy Active.")
            self.autoencoder = None
            self.ae_input_features = 0

        self._main_db_conn = get_db_connection()

        if not mt5.initialize(
            login=int(os.getenv("MT5_LOGIN")),
            password=os.getenv("MT5_PASSWORD"),
            server=os.getenv("MT5_SERVER")
        ):
            log_event("[CRITICAL ERROR] MT5 Connection Failed.")
            self.running = False
        else:
            log_event("Broker Bridge Secured. Apex Vectoring Active.")
            sym_info = mt5.symbol_info("XAUUSD")
            if sym_info:
                with ui_lock:
                    ui_data["contract_size"] = sym_info.trade_contract_size
            self.update_financial_metrics()

            if mt5.market_book_add("XAUUSD"):
                log_event("L2 Order Book Stream Requested.")
            else:
                log_event("[WARNING] Broker L2 Access Denied. L1 Proxy Active.")

    def get_target_level(self):
        with state_lock:
            return self._target_level

    def set_target_level(self, val):
        with state_lock:
            self._target_level = val

    def get_last_trade_time(self):
        with state_lock:
            return self._last_trade_close_time

    def set_last_trade_time(self, val):
        with state_lock:
            self._last_trade_close_time = val

    def get_hmm_snapshot(self):
        with hmm_lock:
            return self._hmm_model, self._hmm_sorted_idx

    def set_hmm_snapshot(self, model, sorted_idx):
        with hmm_lock:
            self._hmm_model = model
            self._hmm_sorted_idx = sorted_idx

    def train_hmm(self):
        try:
            rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 1000)
            if rates is None or len(rates) < 100:
                return

            df = pd.DataFrame(rates)
            df['ret'] = np.log(df['close'] / df['close'].shift(1))
            df['vol'] = df['ret'].rolling(60).std()
            df['hl_spread'] = df['high'] - df['low']
            df['sma_dist'] = (
                (df['close'] - df['close'].rolling(60).mean()) /
                (df['close'].rolling(60).std() + 1e-8)
            )
            df.dropna(inplace=True)

            new_model = GaussianHMM(n_components=3, covariance_type="full", n_iter=100)
            new_model.fit(df[['ret', 'vol', 'hl_spread', 'sma_dist']])

            features = df[['ret', 'vol', 'hl_spread', 'sma_dist']].values
            vol_means = [
                df[new_model.predict(features) == i]['vol'].mean()
                for i in range(3)
            ]
            new_sorted_idx = np.argsort(vol_means)

            self.set_hmm_snapshot(new_model, new_sorted_idx)
            self.last_hmm_train_time = time.time()
            log_event("HMM Regime Matrix Updated & Locked.")
        except Exception as e:
            log_event(f"[ERROR] HMM Training Failed: {e}")

    def update_financial_metrics(self):
        with ui_lock:
            ui_data["current_lot"] = MANUAL_FIXED_LOT
            ui_data["proj_risk"] = (
                MANUAL_FIXED_LOT * STEALTH_SL_DISTANCE * ui_data["contract_size"]
            )

    def audit_daily_pnl(self):
        ny_now = datetime.now(ZoneInfo("America/New_York"))
        today_start = datetime(
            ny_now.year, ny_now.month, ny_now.day,
            tzinfo=ZoneInfo("America/New_York")
        )
        deals = mt5.history_deals_get(today_start, ny_now + timedelta(days=1))
        daily_total = 0.0

        if deals:
            for deal in deals:
                if deal.magic == 777 and deal.symbol == "XAUUSD":
                    daily_total += (deal.profit + deal.commission + deal.swap)

        with ui_lock:
            ui_data["daily_pnl"] = daily_total
            if daily_total <= -MAX_DAILY_LOSS:
                self.kill_switch_engaged = True
                ui_data["kill_switch"] = (
                    f"[bold red]HALTED: LOSS CAP HIT (-${abs(daily_total):.2f})[/bold red]"
                )
            else:
                self.kill_switch_engaged = False
                ui_data["kill_switch"] = "[bold green]ARMED (SAFE)[/bold green]"

    def initialize_memory_bank(self):
        conn = get_db_connection()
        conn.close()

    def check_blacklist(self, current_vol, current_z, current_mse, current_dist):
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT volatility, z_score, mse_error, magnet_distance FROM failed_trades"
            )
            historical_losses = cursor.fetchall()
        finally:
            conn.close()

        if not historical_losses:
            return False
        for loss in historical_losses:
            hist_vol, hist_z, hist_mse, hist_dist = loss
            distance = math.sqrt(
                ((current_vol - hist_vol) * 1000) ** 2 +
                (current_z - hist_z) ** 2 +
                ((current_mse - hist_mse) * 100) ** 2 +
                (current_dist - hist_dist) ** 2
            )
            if distance < 0.5:
                return True
        return False

    def is_rollover_dead_zone(self):
        now_ny = datetime.now(ZoneInfo("America/New_York"))
        return (now_ny.hour == 16 and now_ny.minute >= 45) or (now_ny.hour == 17)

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
            "comment": "ANE_V16.6_CLOSE",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        return mt5.order_send(request)

    def async_executor(self, request, price, current_vol, current_z, current_mse, current_dist):
        send_time = time.time()
        result = mt5.order_send(request)
        latency_ms = (time.time() - send_time) * 1000

        if result is None:
            log_event("[API ERROR] order_send returned None — possible timeout.")
            return

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            slippage_pts = abs(result.price - price)
            latency_str = (
                f"[bold red]{latency_ms:.0f}ms[/bold red]"
                if latency_ms > 2000
                else f"{latency_ms:.0f}ms"
            )
            log_event(
                f">>> TKT {result.order} | Latency: {latency_str} | Slip: {slippage_pts:.2f}pts"
            )
            Thread(
                target=self.threaded_stealth_manager,
                args=(result.order, request["volume"], result.price,
                      request["type"], current_vol, current_z,
                      current_mse, current_dist),
                daemon=True
            ).start()
        else:
            log_event(f"[API ERROR] Retcode {result.retcode}: {result.comment}")

    def threaded_stealth_manager(self, ticket, volume, open_price, trade_type,
                                  current_vol, current_z, current_mse, current_dist):
        trade_active = True
        profit_locked = False

        if trade_type == mt5.ORDER_TYPE_BUY:
            commission_offset_price = open_price + 0.25
            stealth_sl = open_price - STEALTH_SL_DISTANCE
            extreme_price_seen = open_price
        else:
            commission_offset_price = open_price - 0.25
            stealth_sl = open_price + STEALTH_SL_DISTANCE
            extreme_price_seen = open_price

        while trade_active:
            if not self.running:
                log_event(f"[SHUTDOWN] Engine stopping — force-closing ticket {ticket}.")
                live_tick = mt5.symbol_info_tick("XAUUSD")
                if live_tick:
                    if trade_type == mt5.ORDER_TYPE_BUY:
                        self.close_position(ticket, volume, live_tick.bid, mt5.ORDER_TYPE_SELL)
                    else:
                        self.close_position(ticket, volume, live_tick.ask, mt5.ORDER_TYPE_BUY)
                self.set_last_trade_time(time.time())
                with ui_lock:
                    ui_data["stealth_sl"] = "-"
                return

            live_tick = mt5.symbol_info_tick("XAUUSD")
            if live_tick is None:
                time.sleep(0.1)
                continue

            with ui_lock:
                ui_data["stealth_sl"] = stealth_sl

            if trade_type == mt5.ORDER_TYPE_BUY:
                current_profit_dist = live_tick.bid - open_price
                if current_profit_dist >= TRAIL_ACTIVATION:
                    if not profit_locked:
                        log_event("[STEALTH] Commission Secured. Shadowing Bull Trend.")
                        profit_locked = True
                    new_stealth_sl = max(live_tick.bid - TIGHT_TRAIL_DIST, commission_offset_price)
                else:
                    if live_tick.bid > extreme_price_seen:
                        extreme_price_seen = live_tick.bid
                    new_stealth_sl = extreme_price_seen - STEALTH_SL_DISTANCE

                if new_stealth_sl > stealth_sl:
                    stealth_sl = new_stealth_sl
                sl_hit = live_tick.bid <= stealth_sl
                close_price = live_tick.bid
                close_type = mt5.ORDER_TYPE_SELL
                locked_alpha = stealth_sl >= commission_offset_price

            else:
                current_profit_dist = open_price - live_tick.ask
                if current_profit_dist >= TRAIL_ACTIVATION:
                    if not profit_locked:
                        log_event("[STEALTH] Commission Secured. Shadowing Bear Trend.")
                        profit_locked = True
                    new_stealth_sl = min(live_tick.ask + TIGHT_TRAIL_DIST, commission_offset_price)
                else:
                    if live_tick.ask < extreme_price_seen:
                        extreme_price_seen = live_tick.ask
                    new_stealth_sl = extreme_price_seen + STEALTH_SL_DISTANCE

                if new_stealth_sl < stealth_sl:
                    stealth_sl = new_stealth_sl
                sl_hit = live_tick.ask >= stealth_sl
                close_price = live_tick.ask
                close_type = mt5.ORDER_TYPE_BUY
                locked_alpha = stealth_sl <= commission_offset_price

            if sl_hit:
                close_req = self.close_position(ticket, volume, close_price, close_type)

                if close_req and close_req.retcode == mt5.TRADE_RETCODE_DONE:
                    if locked_alpha:
                        log_event(f"[STEALTH] Alpha Locked at {stealth_sl:.2f}")
                    else:
                        log_event("[STEALTH] SL Hit. Logging Vector to Loss Ledger.")
                        timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M:%S")
                        conn = get_db_connection()
                        try:
                            with db_lock:
                                conn.execute(
                                    '''INSERT INTO failed_trades
                                    (timestamp, volatility, z_score, mse_error, magnet_distance)
                                    VALUES (?, ?, ?, ?, ?)''',
                                    (timestamp, current_vol, current_z, current_mse, current_dist)
                                )
                                conn.commit()
                        finally:
                            conn.close()
                else:
                    retcode = close_req.retcode if close_req else "None"
                    log_event(f"[WARN] Close order failed. Retcode: {retcode}")

                self.audit_daily_pnl()
                self.set_last_trade_time(time.time())
                trade_active = False
                with ui_lock:
                    ui_data["stealth_sl"] = "-"

            time.sleep(0.001)

    def overwatch_engine(self):
        self.train_hmm()

        while self.running:
            try:
                account = mt5.account_info()
                if account:
                    with ui_lock:
                        ui_data["balance"] = account.balance
                        ui_data["equity"] = account.equity
                    self.update_financial_metrics()
                    self.audit_daily_pnl()

                if time.time() - self.last_hmm_train_time > 3600:
                    self.train_hmm()

                hmm_model, hmm_sorted_idx = self.get_hmm_snapshot()
                if hmm_model is not None and hmm_sorted_idx is not None:
                    rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 65)
                    if rates is not None and len(rates) >= 60:
                        df = pd.DataFrame(rates)
                        df['ret'] = np.log(df['close'] / df['close'].shift(1))
                        df['vol'] = df['ret'].rolling(60).std()
                        df['hl_spread'] = df['high'] - df['low']
                        df['sma_dist'] = (
                            (df['close'] - df['close'].rolling(60).mean()) /
                            (df['close'].rolling(60).std() + 1e-8)
                        )
                        df.dropna(inplace=True)

                        features = df[['ret', 'vol', 'hl_spread', 'sma_dist']].tail(1)
                        probs = hmm_model.predict_proba(features)[0]
                        max_prob = float(np.max(probs))
                        current_state = int(np.argmax(probs))

                        with ui_lock:
                            ui_data["hmm_confidence"] = max_prob * 100
                            if max_prob < 0.80 or current_state == hmm_sorted_idx[1]:
                                ui_data["regime"] = "THE VOID (STAND DOWN)"
                            elif current_state == hmm_sorted_idx[0]:
                                ui_data["regime"] = "TREND (APEX ROUTING)"
                            elif current_state == hmm_sorted_idx[2]:
                                ui_data["regime"] = "KILL_ZONE (TRAPS ACTIVE)"

                lookback_start = int(time.time()) - (4 * 3600)
                ticks = mt5.copy_ticks_from(
                    "XAUUSD", lookback_start, 50000, mt5.COPY_TICKS_ALL
                )
                if ticks is not None and len(ticks) > 0:
                    df_t = pd.DataFrame(ticks)
                    current_time_sec = time.time()

                    df_t['age'] = current_time_sec - df_t['time']
                    decay_rate = np.log(2) / 7200
                    df_t['weight'] = np.exp(-decay_rate * df_t['age'])
                    df_t['weight'] = np.where(
                        df_t['age'] < 3600, df_t['weight'] * 3.0, df_t['weight']
                    )

                    df_t['lvl'] = np.round(df_t['ask'] * 2) / 2
                    weighted_volume_profile = df_t.groupby('lvl')['weight'].sum()

                    safe_magnet = weighted_volume_profile.idxmax()
                    self.set_target_level(safe_magnet)

                    with ui_lock:
                        ui_data["magnet"] = safe_magnet

                    live_tick = mt5.symbol_info_tick("XAUUSD")
                    if live_tick:
                        gap = abs(live_tick.ask - safe_magnet)
                        log_event(f"[RADAR] Magnet: {safe_magnet:.2f} | Gap: {gap:.2f} pts")
                else:
                    log_event("[WARN] No tick data returned for magnet calculation.")

            except Exception as e:
                log_event(f"[OVERWATCH ERROR] {type(e).__name__}: {e}")

            time.sleep(3)

    def sniper_engine(self):
        while self.running:
            with ui_lock:
                kill_engaged = self.kill_switch_engaged
                regime = ui_data["regime"]
                lot_size = float(ui_data['current_lot'])

            if kill_engaged:
                with ui_lock:
                    ui_data["trade_status"] = "[bold red]HALTED: DAILY LOSS CAP HIT[/bold red]"
                time.sleep(10)
                continue

            if self.is_rollover_dead_zone():
                with ui_lock:
                    ui_data["trade_status"] = "SYSTEM HALTED: NY DEAD ZONE"
                time.sleep(60)
                continue

            time_since_last_trade = time.time() - self.get_last_trade_time()
            if time_since_last_trade < POST_TRADE_COOLDOWN:
                remaining_time = int(POST_TRADE_COOLDOWN - time_since_last_trade)
                with ui_lock:
                    ui_data["trade_status"] = (
                        f"[bold yellow]ASYMMETRIC COOLDOWN: {remaining_time}s[/bold yellow]"
                    )
                time.sleep(1)
                continue

            tick = mt5.symbol_info_tick("XAUUSD")
            if tick is None:
                continue

            if tick.time_msc != self.last_tick_time:
                self.last_tick_time = tick.time_msc
                with ui_lock:
                    ui_data["ask"] = tick.ask
                    ui_data["bid"] = tick.bid

                book = mt5.market_book_get("XAUUSD")
                ofi_clear = True
                if book and len(book) > 0:
                    bids = sum(item.volume for item in book if item.type == mt5.BOOK_TYPE_BUY)
                    asks = sum(item.volume for item in book if item.type == mt5.BOOK_TYPE_SELL)
                    total = bids + asks
                    if total > 0:
                        bid_ratio = bids / total
                        ask_ratio = asks / total
                        wall_detected = (
                            ask_ratio > (OFI_WALL_MULTIPLIER / (OFI_WALL_MULTIPLIER + 1)) or
                            bid_ratio > (OFI_WALL_MULTIPLIER / (OFI_WALL_MULTIPLIER + 1))
                        )
                    else:
                        wall_detected = False

                    with ui_lock:
                        if wall_detected:
                            ofi_clear = False
                            ui_data["ofi_status"] = (
                                f"[bold red]DANGER: ORDER WALL DETECTED[/bold red]"
                            )
                        else:
                            ui_data["ofi_status"] = (
                                f"[bold green]L2 CLEAR ({bids:.0f} vs {asks:.0f})[/bold green]"
                            )
                else:
                    with ui_lock:
                        ui_data["ofi_status"] = (
                            "[bold yellow]L2 UNAVAILABLE. L1 PROXY ACTIVE.[/bold yellow]"
                        )

                positions = mt5.positions_get(symbol="XAUUSD")
                open_ane_trades = (
                    len([p for p in positions if p.magic == 777]) if positions else 0
                )

                with ui_lock:
                    if open_ane_trades >= MAX_OPEN_POSITIONS:
                        ui_data["trade_status"] = "[bold cyan]MFT ENGAGED: TRADE ACTIVE[/bold cyan]"
                    else:
                        ui_data["trade_status"] = (
                            "AWAITING QUANT ALIGNMENT" if book else "AWAITING ALIGNMENT"
                        )

                regime_hot = "KILL_ZONE" in regime
                if not regime_hot and TREND_OVERRIDE and "TREND" in regime:
                    regime_hot = True

                if regime_hot and open_ane_trades < MAX_OPEN_POSITIONS and ofi_clear:
                    safe_target = self.get_target_level()
                    dist_to_ask = abs(tick.ask - safe_target)
                    dist_to_bid = abs(tick.bid - safe_target)
                    current_dist = min(dist_to_ask, dist_to_bid)

                    if current_dist < self.current_magnet_dist:
                        rates = mt5.copy_rates_from_pos("XAUUSD", mt5.TIMEFRAME_M1, 0, 60)
                        if rates is not None and len(rates) > 0:
                            df = pd.DataFrame(rates)
                            df['ret'] = np.log(df['close'] / df['close'].shift(1))
                            df['vol'] = df['ret'].rolling(60).std()
                            df['hl_spread'] = df['high'] - df['low']
                            df['sma_dist'] = (
                                (df['close'] - df['close'].rolling(60).mean()) /
                                (df['close'].rolling(60).std() + 1e-8)
                            )
                            df.dropna(inplace=True)
                            if not df.empty:
                                last = df.iloc[-1]
                                current_vol = float(last['vol'])
                                current_z = float(last['sma_dist'])
                                hl_spread = float(last['hl_spread'])
                                ret = float(last['ret'])
                            else:
                                current_vol, current_z = 0.002, 0.0
                                hl_spread, ret = 0.5, 0.0
                        else:
                            current_vol, current_z = 0.002, 0.0
                            hl_spread, ret = 0.5, 0.0

                        current_mse = 0.025
                        if self.autoencoder is not None:
                            try:
                                input_data = np.array(
                                    [[ret, current_vol, hl_spread, current_z]]
                                )
                                if self.ae_input_features > 0:
                                    if input_data.shape[1] != self.ae_input_features:
                                        log_event(
                                            f"[WARN] AE input shape mismatch: "
                                            f"got {input_data.shape[1]}, "
                                            f"expected {self.ae_input_features}. "
                                            f"Using math proxy."
                                        )
                                        raise ValueError("shape mismatch")
                                pred = self.autoencoder.predict(input_data, verbose=0)
                                current_mse = float(np.mean(np.square(input_data - pred)))
                            except Exception as e:
                                if not self.ae_error_logged:
                                    log_event(
                                        f"[WARN] Keras Model Error: {e}. Math Proxy active."
                                    )
                                    self.ae_error_logged = True
                                current_mse = float(abs(current_z * 0.01))

                        if not self.check_blacklist(current_vol, current_z, current_mse, current_dist):
                            acquired = trade_exec_lock.acquire(blocking=False)
                            if not acquired:
                                log_event("[EXEC] Execution lock held — skipping duplicate.")
                                time.sleep(0.001)
                                continue

                            try:
                                if tick.ask < safe_target:
                                    trade_direction = mt5.ORDER_TYPE_BUY
                                    price = tick.ask
                                    log_event("Executing BUY (Price Below Kinetic Magnet)")
                                else:
                                    trade_direction = mt5.ORDER_TYPE_SELL
                                    price = tick.bid
                                    log_event("Executing SELL (Price Above Kinetic Magnet)")

                                request = {
                                    "action": mt5.TRADE_ACTION_DEAL,
                                    "symbol": "XAUUSD",
                                    "volume": lot_size,
                                    "type": trade_direction,
                                    "price": price,
                                    "deviation": 10,
                                    "magic": 777,
                                    "comment": "ANE_V16.6_MFT",
                                    "type_time": mt5.ORDER_TIME_GTC,
                                    "type_filling": mt5.ORDER_FILLING_IOC,
                                }

                                Thread(
                                    target=self.async_executor,
                                    args=(request, price, current_vol, current_z,
                                          current_mse, current_dist),
                                    daemon=True
                                ).start()
                            finally:
                                trade_exec_lock.release()

            time.sleep(0.001)


def generate_dashboard():
    with ui_lock:
        data = ui_data.copy()
        data["logs"] = list(ui_data["logs"])

    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="upper", size=14),
        Layout(name="lower", size=14)
    )
    layout["upper"].split_row(Layout(name="account"), Layout(name="radar"))
    layout["lower"].split_row(Layout(name="trade"), Layout(name="logs"))

    layout["header"].update(
        Panel(
            Text("ANE v16.6: APEX PRO CORE", justify="center", style="bold cyan"),
            border_style="cyan"
        )
    )

    account_table = Table.grid(padding=1)
    account_table.add_column(style="cyan", justify="left")
    account_table.add_column(style="bold white", justify="right")
    account_table.add_row("Execution Node:", "Equinix LD4 Sync")
    account_table.add_row("Live Balance:", f"${data['balance']:,.2f}")
    account_table.add_row("Live Equity:", f"${data['equity']:,.2f}")
    account_table.add_row("", "")
    pnl_color = "bold green" if data["daily_pnl"] >= 0 else "bold red"
    account_table.add_row(
        f"Daily Net PnL (Max -${MAX_DAILY_LOSS}):",
        f"[{pnl_color}]${data['daily_pnl']:,.2f}[/{pnl_color}]"
    )
    account_table.add_row("Kill-Switch Status:", data["kill_switch"])
    layout["account"].update(
        Panel(account_table, title="[ Capital Guard & Risk Limit ]", border_style="cyan")
    )

    radar_style = "bold yellow" if "VOID" in data["regime"] else "bold green"
    radar_table = Table.grid(padding=1)
    radar_table.add_column(style="magenta", justify="left")
    radar_table.add_column(style=radar_style, justify="right")
    radar_table.add_row("Tri-State Router:", data["regime"])
    radar_table.add_row("HMM Confidence:", f"{data['hmm_confidence']:.1f}%")
    radar_table.add_row("L2 Order Flow (OFI):", data["ofi_status"])
    radar_table.add_row("Kinetic Decay Magnet:", f"{data['magnet']:.2f}")
    radar_table.add_row("Global Sync Ask/Bid:", f"{data['ask']:.2f} / {data['bid']:.2f}")
    layout["radar"].update(
        Panel(radar_table, title="[ Tri-State Master Router ]", border_style="magenta")
    )

    trade_table = Table.grid(padding=1)
    trade_table.add_column(style="yellow", justify="left")
    trade_table.add_column(style="bold white", justify="right")
    trade_table.add_row("Agent Status:", data["trade_status"])
    sl_display = (
        f"{data['stealth_sl']:.2f}"
        if isinstance(data['stealth_sl'], float)
        else data['stealth_sl']
    )
    trade_table.add_row("Wave Rider Trail:", sl_display)
    trade_table.add_row("Volume Fixed To:", f"{data['current_lot']} Lots")
    trade_table.add_row("", "")
    trade_table.add_row(
        "Max Risk Exposure:",
        f"[bold red]-${data['proj_risk']:,.2f}[/bold red]"
    )
    layout["trade"].update(
        Panel(trade_table, title="[ Asynchronous Execution ]", border_style="yellow")
    )

    log_text = "\n".join(data["logs"])
    layout["logs"].update(
        Panel(log_text, title="[ Quantum Event Ledger ]", border_style="green")
    )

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
            log_event("[SYSTEM] Shutdown signal received. Closing open trades...")
            engine.running = False
            time.sleep(2.0)
            mt5.market_book_release("XAUUSD")
            mt5.shutdown()
            console.print(
                "\n[SYSTEM] L2 Connection Severed. Engine Safely Terminated.",
                style="bold red"
            )
