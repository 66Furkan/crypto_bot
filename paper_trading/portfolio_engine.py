"""Çoklu Coin Gerçek Zamanlı Paper Trading Tarayıcısı (Sanal Bakiye + Atomik Durum Kaydı)."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import BotConfig
from data.binance_client import BinanceDataClient, TIMEFRAME_TO_MS
from paper_trading.state_store import StateStore
from risk.risk_manager import Position, RiskManager, TradeRecord
from strategy.base import SignalType
from strategy.factory import create_strategy

logger = logging.getLogger("crypto_bot.paper_portfolio")


class PortfolioPaperEngine:
    """Birden fazla sembolü gerçek Binance kapanmış mumlarıyla tarayan sanal portföy motoru."""

    def __init__(
        self,
        config: BotConfig,
        strategy_name: Optional[str] = None,
        data_client: Optional[BinanceDataClient] = None,
        state_file: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.strategy_name = strategy_name or config.strategy.strategy_name
        self.symbols = list(config.trading.portfolio_symbols)
        self.data_client = data_client or BinanceDataClient(
            testnet=False,
            cache_dir=config.data_cache_dir,
        )

        port_risk_cfg = copy.deepcopy(config.risk)
        port_risk_cfg.max_open_positions = max(1, port_risk_cfg.portfolio_max_open_positions)
        self.risk_manager = RiskManager(port_risk_cfg, config.trading)
        self.state_store = StateStore(state_file or (config.logs_dir / "portfolio_paper_state.json"))

        self.cash: float = float(config.trading.initial_balance)
        self.positions: Dict[str, Position] = {}
        self.trades: List[TradeRecord] = []
        self.last_processed_ts: Dict[str, str] = {}
        self.cooldown_remaining: Dict[str, int] = {}
        self._load_state()

    def _load_state(self) -> None:
        state = self.state_store.load()
        if not state:
            return
        self.cash = float(state.get("cash", self.cash))
        self.positions = {
            sym: Position.from_dict(pos) for sym, pos in state.get("positions", {}).items()
        }
        self.trades = [TradeRecord(**t) for t in state.get("trades", [])]
        self.last_processed_ts = dict(state.get("last_processed_ts", {}))
        self.cooldown_remaining = {k: int(v) for k, v in state.get("cooldown_remaining", {}).items()}
        self.risk_manager.import_state(state.get("risk_state", {}))
        logger.info(
            "Portföy paper durumu yüklendi | Nakit=%.2f USDT | Açık Pozisyon=%d (%s) | İşlem=%d",
            self.cash,
            len(self.positions),
            ", ".join(self.positions.keys()) or "YOK",
            len(self.trades),
        )

    def _persist_state(self) -> None:
        self.state_store.save(
            {
                "symbols": self.symbols,
                "strategy": self.strategy_name,
                "cash": round(self.cash, 6),
                "positions": {sym: pos.to_dict() for sym, pos in self.positions.items()},
                "trades": [t.to_dict() for t in self.trades],
                "last_processed_ts": self.last_processed_ts,
                "cooldown_remaining": self.cooldown_remaining,
                "risk_state": self.risk_manager.export_state(),
            }
        )

    def run_once(self) -> None:
        """Tüm portföy sembollerinde yeni kapanmış mumları tarar ve sanal emirleri işler."""
        commission_rate = self.config.trading.effective_commission_rate
        slippage_rate = self.config.trading.effective_slippage_rate
        strategy = create_strategy(self.strategy_name, self.config.indicators, self.config.strategy)

        for sym in self.symbols:
            try:
                df = self.data_client.fetch_historical_klines(
                    symbol=sym,
                    interval=self.config.trading.timeframe,
                    limit_total=300,
                    use_cache=False,
                )
            except Exception as exc:
                logger.error("Veri alınamadı (%s): %s", sym, exc)
                continue

            if df.empty:
                continue

            latest_ts = str(df["timestamp"].iloc[-1])
            if self.last_processed_ts.get(sym) == latest_ts:
                continue

            self.last_processed_ts[sym] = latest_ts
            last_row = df.iloc[-1]
            bar_close = float(last_row["close"])
            bar_high = float(last_row["high"])
            bar_low = float(last_row["low"])
            bar_date = pd.Timestamp(last_row["timestamp"]).date()

            cur_equity = self.cash + sum(
                p.quantity * (bar_close if s == sym else p.entry_price)
                for s, p in self.positions.items()
            )
            self.risk_manager.on_new_bar(bar_date, cur_equity)

            eval_res = strategy.evaluate_latest_closed_bar(df)
            cur_atr = eval_res.get("atr")
            signal = eval_res["signal"]
            reason = eval_res["signal_reason"]

            if self.cooldown_remaining.get(sym, 0) > 0:
                self.cooldown_remaining[sym] -= 1

            # 1) Açık pozisyon kontrolü
            if sym in self.positions:
                pos = self.positions[sym]
                effective_stop = pos.stop_loss
                stop_label = "Breakeven_Stop" if pos.breakeven_armed else "Stop_Loss"
                if pos.trailing_stop is not None and pos.trailing_stop > effective_stop:
                    effective_stop = pos.trailing_stop
                    stop_label = "Trailing_Stop"

                if bar_low <= effective_stop:
                    self._close_position(sym, effective_stop, latest_ts, stop_label, commission_rate, slippage_rate)
                elif np.isfinite(pos.take_profit) and bar_high >= pos.take_profit:
                    self._close_position(sym, pos.take_profit, latest_ts, "Take_Profit", commission_rate, slippage_rate)
                elif signal == SignalType.SELL.value:
                    self._close_position(sym, bar_close, latest_ts, f"Signal_SELL ({reason})", commission_rate, slippage_rate)
                else:
                    self.risk_manager.update_trailing_stop(pos, bar_high, atr=cur_atr)

            # 2) Yeni giriş kontrolü
            elif signal == SignalType.BUY.value and self.cooldown_remaining.get(sym, 0) == 0:
                decision = self.risk_manager.can_open_position(len(self.positions), cur_equity)
                if decision.allowed:
                    entry_price = bar_close * (1.0 + slippage_rate)
                    qty = self.risk_manager.calculate_position_size(self.cash, cur_equity, entry_price, atr=cur_atr)
                    if qty > 0:
                        notional = qty * entry_price
                        entry_fee = notional * commission_rate
                        if self.cash >= notional + entry_fee:
                            self.cash -= notional + entry_fee
                            sl, tp, tr_sl = self.risk_manager.compute_exit_levels(entry_price, atr=cur_atr)
                            self.positions[sym] = Position(
                                symbol=sym,
                                side="LONG",
                                entry_time=latest_ts,
                                entry_price=entry_price,
                                quantity=qty,
                                entry_fee=entry_fee,
                                stop_loss=sl,
                                take_profit=tp,
                                trailing_stop=tr_sl,
                                highest_price=entry_price,
                                signal_reason=reason,
                            )
                            logger.info(
                                "[PORTFOLIO PAPER BUY] %s | Fiyat=%.4f | Miktar=%.6f | SL=%.4f | Neden=%s",
                                sym, entry_price, qty, sl, reason,
                            )

        self._persist_state()

    def _close_position(
        self,
        sym: str,
        market_price: float,
        exit_time_iso: str,
        exit_reason: str,
        commission_rate: float,
        slippage_rate: float,
    ) -> None:
        pos = self.positions.pop(sym)
        exit_price = market_price * (1.0 - slippage_rate)
        proceeds = pos.quantity * exit_price
        exit_fee = proceeds * commission_rate
        total_fee = pos.entry_fee + exit_fee
        entry_cost = pos.quantity * pos.entry_price
        net_pnl = (proceeds - entry_cost) - total_fee
        pnl_pct = (net_pnl / (entry_cost + pos.entry_fee)) * 100.0 if entry_cost > 0 else 0.0
        self.cash += proceeds - exit_fee

        trade = TradeRecord(
            timestamp=pos.entry_time,
            exit_time=exit_time_iso,
            symbol=sym,
            side=pos.side,
            entry_price=round(pos.entry_price, 4),
            exit_price=round(exit_price, 4),
            quantity=pos.quantity,
            fee=round(total_fee, 4),
            pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 4),
            stop_loss=round(pos.stop_loss, 4),
            take_profit=round(pos.take_profit, 4) if np.isfinite(pos.take_profit) else 0.0,
            signal_reason=pos.signal_reason,
            exit_reason=exit_reason,
        )
        self.trades.append(trade)
        self.risk_manager.register_trade_result(net_pnl)
        if net_pnl < 0 and self.config.risk.cooldown_bars > 0:
            self.cooldown_remaining[sym] = self.config.risk.cooldown_bars
        logger.info(
            "[PORTFOLIO PAPER SELL] %s | Çıkış=%.4f | P/L=%.2f USDT (%.2f%%) | Nakit=%.2f | Neden=%s",
            sym, exit_price, net_pnl, pnl_pct, self.cash, exit_reason,
        )

    def run_forever(self) -> None:
        """Periyodik olarak tüm portföyü tarar (Ctrl+C ile güvenle durdurulur)."""
        poll_sec = max(30.0, min(300.0, TIMEFRAME_TO_MS.get(self.config.trading.timeframe, 86_400_000) / 1000 / 24))
        logger.info(
            "Çoklu Coin Paper Tarayıcı başladı | Semboller=%s | Timeframe=%s | Strateji=%s | Kontrol=%.0f sn",
            ", ".join(self.symbols),
            self.config.trading.timeframe,
            self.strategy_name,
            poll_sec,
        )
        try:
            while True:
                self.run_once()
                time.sleep(poll_sec)
        except KeyboardInterrupt:
            logger.info("Kullanıcı tarafından durduruldu; portföy durumu kaydediliyor...")
            self._persist_state()
