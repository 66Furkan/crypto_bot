"""Look-ahead bias içermeyen olay tabanlı (bar-by-bar) backtest motoru."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from config.settings import BotConfig
from risk.risk_manager import Position, RiskManager, TradeRecord
from strategy.base import BaseStrategy, SignalType

logger = logging.getLogger("crypto_bot.backtest")

BARS_PER_YEAR = {
    "1m": 525_600,
    "5m": 105_120,
    "15m": 35_040,
    "30m": 17_520,
    "1h": 8_760,
    "4h": 2_190,
    "1d": 365,
}


@dataclass
class BacktestResult:
    """Backtest çıktı paketi (özet metrikler, işlemler, equity eğrisi ve sinyal verisi)."""

    metrics: dict
    trades: List[TradeRecord]
    equity_curve: pd.DataFrame
    signals_df: pd.DataFrame


class BacktestEngine:
    """Geçmiş veride komisyon, slippage ve sabit/ATR risk kurallarıyla gerçekçi backtest çalıştırır.

    LOOK-AHEAD BIAS KURALI:
    Bar `i-1` kapanışında üretilen sinyal ve ATR değeri, yalnızca bir sonraki bar `i`'nin
    `open` fiyatından (slippage uygulanarak) işleme alınır.
    """

    def __init__(self, config: BotConfig, strategy: BaseStrategy) -> None:
        self.config = config
        self.strategy = strategy
        self.risk_manager = RiskManager(config.risk, config.trading)

    def run(self, df: pd.DataFrame) -> BacktestResult:
        if df.empty or len(df) < 5:
            raise ValueError("Backtest için yeterli mum verisi yok.")

        signals_df = self.strategy.generate_signals(df).reset_index(drop=True)
        has_atr = "atr" in signals_df.columns

        cash = float(self.config.trading.initial_balance)
        self.risk_manager.reset_state(cash)

        position: Optional[Position] = None
        trades: List[TradeRecord] = []
        equity_rows: List[dict] = []

        commission_rate = self.config.trading.commission_rate
        slippage_rate = self.config.trading.slippage_rate

        for i in range(len(signals_df)):
            row = signals_df.iloc[i]
            ts = pd.Timestamp(row["timestamp"])
            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])

            mark_equity = cash + (position.quantity * bar_open if position else 0.0)
            self.risk_manager.on_new_bar(ts.date(), mark_equity)

            # Bir önceki kapanmış mumun sinyali ve ATR değeri (i == 0 için yok)
            prev_signal = str(signals_df.iloc[i - 1]["signal"]) if i > 0 else SignalType.HOLD.value
            prev_reason = str(signals_df.iloc[i - 1]["signal_reason"]) if i > 0 else ""
            prev_atr: Optional[float] = None
            if i > 0 and has_atr and pd.notna(signals_df.iloc[i - 1]["atr"]):
                prev_atr = float(signals_df.iloc[i - 1]["atr"])

            cur_atr: Optional[float] = (
                float(row["atr"]) if has_atr and pd.notna(row["atr"]) else None
            )

            # 1) Bir önceki mumun SELL sinyali varsa mevcut bar açılışında çık
            if position is not None and prev_signal == SignalType.SELL.value:
                exit_price = bar_open * (1.0 - slippage_rate)
                cash, trade = self._close_position(
                    position=position,
                    cash=cash,
                    exit_price=exit_price,
                    exit_time=ts.isoformat(),
                    exit_reason=f"Signal_SELL ({prev_reason})",
                    commission_rate=commission_rate,
                )
                trades.append(trade)
                self.risk_manager.register_trade_result(trade.pnl)
                position = None

            # 2) Pozisyon yoksa ve önceki mumda BUY sinyali oluştuysa açılışta gir
            if position is None and prev_signal == SignalType.BUY.value:
                decision = self.risk_manager.can_open_position(
                    open_positions_count=0,
                    current_equity=cash,
                )
                if decision.allowed:
                    entry_price = bar_open * (1.0 + slippage_rate)
                    qty = self.risk_manager.calculate_position_size(cash, cash, entry_price, atr=prev_atr)
                    if qty > 0:
                        notional = qty * entry_price
                        entry_fee = notional * commission_rate
                        if cash >= notional + entry_fee:
                            cash -= notional + entry_fee
                            sl, tp, tr_sl = self.risk_manager.compute_exit_levels(entry_price, atr=prev_atr)
                            position = Position(
                                symbol=self.config.trading.symbol,
                                side="LONG",
                                entry_time=ts.isoformat(),
                                entry_price=entry_price,
                                quantity=qty,
                                entry_fee=entry_fee,
                                stop_loss=sl,
                                take_profit=tp,
                                trailing_stop=tr_sl,
                                highest_price=entry_price,
                                signal_reason=prev_reason,
                            )

            # 3) Bar içi Stop-Loss / Trailing-Stop / Take-Profit kontrolü
            if position is not None:
                effective_stop = position.stop_loss
                stop_label = "Stop_Loss"
                if position.trailing_stop is not None and position.trailing_stop > effective_stop:
                    effective_stop = position.trailing_stop
                    stop_label = "Trailing_Stop"

                hit_stop = bar_low <= effective_stop
                hit_tp = np.isfinite(position.take_profit) and (bar_high >= position.take_profit)

                if hit_stop:
                    exit_price = effective_stop * (1.0 - slippage_rate)
                    cash, trade = self._close_position(
                        position=position,
                        cash=cash,
                        exit_price=exit_price,
                        exit_time=ts.isoformat(),
                        exit_reason=stop_label,
                        commission_rate=commission_rate,
                    )
                    trades.append(trade)
                    self.risk_manager.register_trade_result(trade.pnl)
                    position = None
                elif hit_tp:
                    exit_price = position.take_profit * (1.0 - slippage_rate)
                    cash, trade = self._close_position(
                        position=position,
                        cash=cash,
                        exit_price=exit_price,
                        exit_time=ts.isoformat(),
                        exit_reason="Take_Profit",
                        commission_rate=commission_rate,
                    )
                    trades.append(trade)
                    self.risk_manager.register_trade_result(trade.pnl)
                    position = None
                else:
                    self.risk_manager.update_trailing_stop(position, bar_high, atr=cur_atr)

            close_equity = cash + (position.quantity * bar_close if position else 0.0)
            equity_rows.append({"timestamp": ts, "equity": close_equity, "close": bar_close})

        # Backtest sonunda açık pozisyon kalmışsa son kapanış fiyatından kapat
        if position is not None:
            last_row = signals_df.iloc[-1]
            exit_price = float(last_row["close"]) * (1.0 - slippage_rate)
            cash, trade = self._close_position(
                position=position,
                cash=cash,
                exit_price=exit_price,
                exit_time=pd.Timestamp(last_row["timestamp"]).isoformat(),
                exit_reason="End_Of_Backtest",
                commission_rate=commission_rate,
            )
            trades.append(trade)
            self.risk_manager.register_trade_result(trade.pnl)
            equity_rows[-1]["equity"] = cash

        equity_df = pd.DataFrame(equity_rows)
        equity_df["peak"] = equity_df["equity"].cummax()
        equity_df["drawdown_pct"] = (equity_df["equity"] - equity_df["peak"]) / equity_df["peak"] * 100.0

        metrics = self._compute_metrics(
            initial_balance=self.config.trading.initial_balance,
            final_balance=float(equity_df["equity"].iloc[-1]),
            trades=trades,
            equity_df=equity_df,
            timeframe=self.config.trading.timeframe,
        )

        return BacktestResult(
            metrics=metrics,
            trades=trades,
            equity_curve=equity_df,
            signals_df=signals_df,
        )

    @staticmethod
    def _close_position(
        position: Position,
        cash: float,
        exit_price: float,
        exit_time: str,
        exit_reason: str,
        commission_rate: float,
    ) -> tuple[float, TradeRecord]:
        proceeds = position.quantity * exit_price
        exit_fee = proceeds * commission_rate
        total_fee = position.entry_fee + exit_fee

        entry_cost = position.quantity * position.entry_price
        net_pnl = (proceeds - entry_cost) - total_fee
        pnl_pct = (net_pnl / (entry_cost + position.entry_fee)) * 100.0 if entry_cost > 0 else 0.0

        new_cash = cash + proceeds - exit_fee
        tp_val = round(position.take_profit, 4) if np.isfinite(position.take_profit) else 0.0
        trade = TradeRecord(
            timestamp=position.entry_time,
            exit_time=exit_time,
            symbol=position.symbol,
            side=position.side,
            entry_price=round(position.entry_price, 4),
            exit_price=round(exit_price, 4),
            quantity=position.quantity,
            fee=round(total_fee, 4),
            pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 4),
            stop_loss=round(position.stop_loss, 4),
            take_profit=tp_val,
            signal_reason=position.signal_reason,
            exit_reason=exit_reason,
        )
        return new_cash, trade

    @staticmethod
    def _compute_metrics(
        initial_balance: float,
        final_balance: float,
        trades: List[TradeRecord],
        equity_df: pd.DataFrame,
        timeframe: str,
    ) -> dict:
        net_pnl = final_balance - initial_balance
        roi_pct = (net_pnl / initial_balance) * 100.0 if initial_balance > 0 else 0.0

        total_trades = len(trades)
        wins = [t.pnl for t in trades if t.pnl > 0]
        losses = [t.pnl for t in trades if t.pnl <= 0]

        win_rate_pct = (len(wins) / total_trades) * 100.0 if total_trades > 0 else 0.0
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0

        gross_profit = float(np.sum(wins)) if wins else 0.0
        gross_loss = abs(float(np.sum(losses))) if losses else 0.0
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        max_drawdown_pct = float(abs(equity_df["drawdown_pct"].min())) if not equity_df.empty else 0.0

        returns = equity_df["equity"].pct_change().dropna()
        periods_per_year = BARS_PER_YEAR.get(timeframe, 8_760)
        if len(returns) > 1 and returns.std() > 0:
            sharpe_ratio = float((returns.mean() / returns.std()) * np.sqrt(periods_per_year))
        else:
            sharpe_ratio = 0.0

        max_win_streak = 0
        max_loss_streak = 0
        cur_win = 0
        cur_loss = 0
        for t in trades:
            if t.pnl > 0:
                cur_win += 1
                cur_loss = 0
                max_win_streak = max(max_win_streak, cur_win)
            else:
                cur_loss += 1
                cur_win = 0
                max_loss_streak = max(max_loss_streak, cur_loss)

        return {
            "initial_balance": round(initial_balance, 2),
            "final_balance": round(final_balance, 2),
            "net_pnl": round(net_pnl, 2),
            "roi_pct": round(roi_pct, 2),
            "total_trades": total_trades,
            "win_rate_pct": round(win_rate_pct, 2),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 3) if np.isfinite(profit_factor) else "inf",
            "max_drawdown_pct": round(max_drawdown_pct, 2),
            "sharpe_ratio": round(sharpe_ratio, 3),
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "total_fees": round(sum(t.fee for t in trades), 2),
        }
