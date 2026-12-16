"""Çoklu Coin Portföy Backtest Motoru (Sıfır Look-Ahead + Cooldown + Komisyon Optimizasyonu)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from backtest.engine import BARS_PER_YEAR, BacktestEngine
from config.settings import BotConfig
from risk.risk_manager import Position, RiskManager, TradeRecord
from strategy.base import SignalType
from strategy.factory import create_strategy


@dataclass
class PortfolioBacktestResult:
    """Çoklu coin portföy backtest sonuç paketi."""

    metrics: dict
    per_symbol_summary: List[dict]
    trades: List[TradeRecord]
    equity_curve: pd.DataFrame


class PortfolioBacktestEngine:
    """Birden fazla coini ortak 10.000 USDT sermaye havuzuyla kronolojik olarak test eder.

    Özellikler:
    - Sıfır Look-Ahead Bias: Sembol `s` için `t-1` mumunda kapanan sinyal, `t` mumu açılışında işleme girer.
    - Cooldown: Zararlı kapanış sonrası aynı coinde `cooldown_bars` mum bekleme (çift komisyonu önler).
    - Eşzamanlı pozisyon sınırı (`portfolio_max_open_positions`) ve ortak nakit yönetimi.
    - BNB %25 komisyon indirimi ve Limit emir slippage varsayımı desteği.
    """

    def __init__(self, config: BotConfig, strategy_name: str | None = None) -> None:
        self.config = config
        self.strategy_name = strategy_name or config.strategy.strategy_name

    def run(self, market_data: Dict[str, pd.DataFrame]) -> PortfolioBacktestResult:
        if not market_data:
            raise ValueError("Portföy backtesti için en az bir sembol verisi gereklidir.")

        # 1) Her sembol için kendi strateji sinyallerini bağımsız hesapla
        signals_by_symbol: Dict[str, pd.DataFrame] = {}
        all_timestamps = set()
        for symbol, raw_df in market_data.items():
            if raw_df.empty or len(raw_df) < 10:
                continue
            strategy = create_strategy(self.strategy_name, self.config.indicators, self.config.strategy)
            sig_df = strategy.generate_signals(raw_df).copy()
            sig_df["timestamp"] = pd.to_datetime(sig_df["timestamp"], utc=True)
            sig_df = sig_df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").set_index("timestamp")
            # Bir önceki kapanmış mumun sinyali, nedeni ve ATR'si (sıfır look-ahead)
            sig_df["prev_signal"] = sig_df["signal"].shift(1).fillna(SignalType.HOLD.value)
            sig_df["prev_reason"] = sig_df["signal_reason"].shift(1).fillna("")
            sig_df["prev_atr"] = sig_df["atr"].shift(1) if "atr" in sig_df.columns else np.nan
            signals_by_symbol[symbol] = sig_df
            all_timestamps.update(sig_df.index.tolist())

        if not signals_by_symbol:
            raise ValueError("Geçerli sembol verisi bulunamadı.")

        timeline = sorted(all_timestamps)

        # Portföy risk yöneticisi (maksimum açık pozisyon = portfolio_max_open_positions)
        port_risk_cfg = copy.deepcopy(self.config.risk)
        port_risk_cfg.max_open_positions = max(1, port_risk_cfg.portfolio_max_open_positions)
        risk_manager = RiskManager(port_risk_cfg, self.config.trading)

        cash = float(self.config.trading.initial_balance)
        risk_manager.reset_state(cash)

        commission_rate = self.config.trading.effective_commission_rate
        slippage_rate = self.config.trading.effective_slippage_rate
        cooldown_bars = max(0, int(self.config.risk.cooldown_bars))

        positions: Dict[str, Position] = {}
        cooldown_until_idx: Dict[str, int] = {}
        last_close_price: Dict[str, float] = {}
        trades: List[TradeRecord] = []
        equity_rows: List[dict] = []

        for bar_idx, ts in enumerate(timeline):
            # Açılışta tahmini portföy değeri
            open_val = 0.0
            for sym, pos in positions.items():
                if ts in signals_by_symbol[sym].index:
                    open_val += pos.quantity * float(signals_by_symbol[sym].loc[ts, "open"])
                else:
                    open_val += pos.quantity * last_close_price.get(sym, pos.entry_price)
            risk_manager.on_new_bar(ts.date(), cash + open_val)

            # 1) Önce mevcut pozisyonlar için SELL sinyali veya SL/Trailing/TP kontrolü
            for sym in list(positions.keys()):
                df_sym = signals_by_symbol[sym]
                if ts not in df_sym.index:
                    continue
                row = df_sym.loc[ts]
                pos = positions[sym]

                bar_open = float(row["open"])
                bar_high = float(row["high"])
                bar_low = float(row["low"])
                cur_atr = float(row["atr"]) if "atr" in row and pd.notna(row["atr"]) else None
                prev_signal = str(row["prev_signal"])
                prev_reason = str(row["prev_reason"])

                closed_trade = None
                if prev_signal == SignalType.SELL.value:
                    exit_price = bar_open * (1.0 - slippage_rate)
                    cash, closed_trade = BacktestEngine._close_position(
                        pos, cash, exit_price, ts.isoformat(), f"Signal_SELL ({prev_reason})", commission_rate
                    )
                else:
                    effective_stop = pos.stop_loss
                    stop_label = "Breakeven_Stop" if pos.breakeven_armed else "Stop_Loss"
                    if pos.trailing_stop is not None and pos.trailing_stop > effective_stop:
                        effective_stop = pos.trailing_stop
                        stop_label = "Trailing_Stop"

                    hit_stop = bar_low <= effective_stop
                    hit_tp = np.isfinite(pos.take_profit) and (bar_high >= pos.take_profit)

                    if hit_stop:
                        exit_price = effective_stop * (1.0 - slippage_rate)
                        cash, closed_trade = BacktestEngine._close_position(
                            pos, cash, exit_price, ts.isoformat(), stop_label, commission_rate
                        )
                    elif hit_tp:
                        exit_price = pos.take_profit * (1.0 - slippage_rate)
                        cash, closed_trade = BacktestEngine._close_position(
                            pos, cash, exit_price, ts.isoformat(), "Take_Profit", commission_rate
                        )
                    else:
                        risk_manager.update_trailing_stop(pos, bar_high, atr=cur_atr)

                if closed_trade is not None:
                    trades.append(closed_trade)
                    risk_manager.register_trade_result(closed_trade.pnl)
                    del positions[sym]
                    if closed_trade.pnl < 0 and cooldown_bars > 0:
                        cooldown_until_idx[sym] = bar_idx + cooldown_bars

            # 2) Yeni giriş sinyallerini kontrol et (açık olmayan ve cooldown'da olmayan semboller)
            for sym, df_sym in signals_by_symbol.items():
                if sym in positions or ts not in df_sym.index:
                    continue
                if bar_idx < cooldown_until_idx.get(sym, -1):
                    continue

                row = df_sym.loc[ts]
                if str(row["prev_signal"]) != SignalType.BUY.value:
                    continue

                # Güncel portföy değeri
                cur_equity = cash + sum(
                    p.quantity * last_close_price.get(s, p.entry_price) for s, p in positions.items()
                )
                decision = risk_manager.can_open_position(len(positions), cur_equity)
                if not decision.allowed:
                    break

                bar_open = float(row["open"])
                prev_atr = float(row["prev_atr"]) if pd.notna(row["prev_atr"]) else None
                entry_price = bar_open * (1.0 + slippage_rate)
                qty = risk_manager.calculate_position_size(cash, cur_equity, entry_price, atr=prev_atr)
                if qty <= 0:
                    continue

                notional = qty * entry_price
                entry_fee = notional * commission_rate
                if cash < notional + entry_fee:
                    continue

                cash -= notional + entry_fee
                sl, tp, tr_sl = risk_manager.compute_exit_levels(entry_price, atr=prev_atr)
                positions[sym] = Position(
                    symbol=sym,
                    side="LONG",
                    entry_time=ts.isoformat(),
                    entry_price=entry_price,
                    quantity=qty,
                    entry_fee=entry_fee,
                    stop_loss=sl,
                    take_profit=tp,
                    trailing_stop=tr_sl,
                    highest_price=entry_price,
                    signal_reason=str(row["prev_reason"]),
                )

            # Bar sonu kapanış fiyatlarını ve portföy değerini güncelle
            close_val = 0.0
            for sym, df_sym in signals_by_symbol.items():
                if ts in df_sym.index:
                    last_close_price[sym] = float(df_sym.loc[ts, "close"])
            for sym, pos in positions.items():
                close_val += pos.quantity * last_close_price.get(sym, pos.entry_price)

            equity_rows.append({"timestamp": ts, "equity": cash + close_val})

        # Dönem sonunda açık kalan pozisyonları son fiyattan kapat
        last_ts = timeline[-1]
        for sym in list(positions.keys()):
            pos = positions[sym]
            exit_price = last_close_price.get(sym, pos.entry_price) * (1.0 - slippage_rate)
            cash, trade = BacktestEngine._close_position(
                pos, cash, exit_price, last_ts.isoformat(), "End_Of_Backtest", commission_rate
            )
            trades.append(trade)
            del positions[sym]
        if equity_rows:
            equity_rows[-1]["equity"] = cash

        equity_df = pd.DataFrame(equity_rows)
        equity_df["peak"] = equity_df["equity"].cummax()
        equity_df["drawdown_pct"] = (equity_df["equity"] - equity_df["peak"]) / equity_df["peak"] * 100.0

        metrics = BacktestEngine._compute_metrics(
            initial_balance=self.config.trading.initial_balance,
            final_balance=float(equity_df["equity"].iloc[-1]),
            trades=trades,
            equity_df=equity_df,
            timeframe=self.config.trading.timeframe,
        )
        metrics["symbols_count"] = len(signals_by_symbol)
        metrics["effective_commission_pct"] = round(commission_rate * 100.0, 4)

        per_symbol_summary = self._build_per_symbol_summary(list(signals_by_symbol.keys()), trades)

        return PortfolioBacktestResult(
            metrics=metrics,
            per_symbol_summary=per_symbol_summary,
            trades=trades,
            equity_curve=equity_df,
        )

    @staticmethod
    def _build_per_symbol_summary(symbols: List[str], trades: List[TradeRecord]) -> List[dict]:
        rows = []
        for sym in symbols:
            sym_trades = [t for t in trades if t.symbol == sym]
            wins = [t for t in sym_trades if t.pnl > 0]
            rows.append(
                {
                    "symbol": sym,
                    "trades": len(sym_trades),
                    "win_rate_pct": round((len(wins) / len(sym_trades)) * 100.0, 1) if sym_trades else 0.0,
                    "net_pnl": round(sum(t.pnl for t in sym_trades), 2),
                    "total_fees": round(sum(t.fee for t in sym_trades), 2),
                }
            )
        return rows
