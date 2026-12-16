"""Gerçek piyasa verisiyle sanal emir çalıştıran Paper Trading motoru."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

from config.settings import BotConfig
from data.binance_client import BinanceDataClient, BinanceKlineStream
from paper_trading.state_store import StateStore
from risk.risk_manager import Position, RiskManager, TradeRecord
from strategy.base import BaseStrategy, SignalType

logger = logging.getLogger("crypto_bot.paper")


class PaperTradingEngine:
    """Gerçek Binance emri göndermeden canlı/akış verisi üzerinde sanal işlemler yürütür."""

    def __init__(
        self,
        config: BotConfig,
        strategy: BaseStrategy,
        data_client: Optional[BinanceDataClient] = None,
        state_file: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.strategy = strategy
        self.data_client = data_client or BinanceDataClient(
            testnet=config.execution.binance_testnet,
            cache_dir=config.data_cache_dir,
        )
        self.risk_manager = RiskManager(config.risk, config.trading)
        self.state_store = StateStore(state_file or (config.logs_dir / "paper_state.json"))

        self.cash: float = float(config.trading.initial_balance)
        self.position: Optional[Position] = None
        self.trades: List[TradeRecord] = []
        self.history_df: pd.DataFrame = pd.DataFrame()
        self._load_persisted_state()

    def _load_persisted_state(self) -> None:
        state = self.state_store.load()
        if not state:
            return
        self.cash = float(state.get("cash", self.cash))
        pos_data = state.get("position")
        self.position = Position.from_dict(pos_data) if pos_data else None
        self.trades = [TradeRecord(**t) for t in state.get("trades", [])]
        self.risk_manager.import_state(state.get("risk_state", {}))
        logger.info(
            "Önceki paper trading durumu yüklendi: Bakiye=%.2f USDT, Açık Pozisyon=%s, İşlem=%d",
            self.cash,
            "VAR" if self.position else "YOK",
            len(self.trades),
        )

    def _persist_state(self) -> None:
        self.state_store.save(
            {
                "symbol": self.config.trading.symbol,
                "cash": round(self.cash, 6),
                "position": self.position.to_dict() if self.position else None,
                "trades": [t.to_dict() for t in self.trades],
                "risk_state": self.risk_manager.export_state(),
            }
        )

    def bootstrap_history(self, initial_df: Optional[pd.DataFrame] = None, warmup_bars: int = 500) -> None:
        """Göstergelerin ve üst zaman dilimi (MTF) EMA'larının ısınması için geçmiş mumları yükler."""
        if initial_df is not None:
            self.history_df = initial_df.copy().reset_index(drop=True)
        else:
            self.history_df = self.data_client.fetch_historical_klines(
                symbol=self.config.trading.symbol,
                interval=self.config.trading.timeframe,
                limit_total=warmup_bars,
                use_cache=False,
            )
        logger.info("Paper trading ısınma verisi hazır: %d mum.", len(self.history_df))

    def on_closed_bar(self, bar: dict) -> Optional[dict]:
        """Kapanmış yeni bir mumu işler, sinyal üretir ve sanal emirleri uygular."""
        bar_ts = pd.Timestamp(bar["timestamp"])
        bar_close = float(bar["close"])
        bar_high = float(bar["high"])
        bar_low = float(bar["low"])

        new_row = pd.DataFrame([bar])
        if self.history_df.empty:
            self.history_df = new_row
        else:
            self.history_df = (
                pd.concat([self.history_df, new_row], ignore_index=True)
                .drop_duplicates(subset=["timestamp"], keep="last")
                .tail(650)
                .reset_index(drop=True)
            )

        current_equity = self.cash + (self.position.quantity * bar_close if self.position else 0.0)
        self.risk_manager.on_new_bar(bar_ts.date(), current_equity)

        eval_res = self.strategy.evaluate_latest_closed_bar(self.history_df)
        cur_atr = eval_res.get("atr")

        # 1) Açık pozisyon varsa önce SL / Trailing Stop / TP kontrolü
        if self.position is not None:
            effective_stop = self.position.stop_loss
            stop_label = "Stop_Loss"
            if self.position.trailing_stop is not None and self.position.trailing_stop > effective_stop:
                effective_stop = self.position.trailing_stop
                stop_label = "Trailing_Stop"

            if bar_low <= effective_stop:
                self._close_virtual_position(effective_stop, bar_ts.isoformat(), stop_label)
            elif bar_high >= self.position.take_profit:
                self._close_virtual_position(self.position.take_profit, bar_ts.isoformat(), "Take_Profit")
            else:
                self.risk_manager.update_trailing_stop(self.position, bar_high, atr=cur_atr)

        # 2) Kapanmış son mum için strateji değerlendirmesi
        signal = eval_res["signal"]
        reason = eval_res["signal_reason"]

        if self.position is not None and signal == SignalType.SELL.value:
            self._close_virtual_position(bar_close, bar_ts.isoformat(), f"Signal_SELL ({reason})")
        elif self.position is None and signal == SignalType.BUY.value:
            decision = self.risk_manager.can_open_position(0, self.cash)
            if decision.allowed:
                self._open_virtual_position(bar_close, bar_ts.isoformat(), reason, atr=cur_atr)
            else:
                logger.info("BUY sinyali risk filtresi tarafından engellendi: %s", decision.reason)

        self._persist_state()
        return eval_res

    def _open_virtual_position(
        self,
        market_price: float,
        timestamp_iso: str,
        reason: str,
        atr: Optional[float] = None,
    ) -> None:
        entry_price = market_price * (1.0 + self.config.trading.slippage_rate)
        qty = self.risk_manager.calculate_position_size(self.cash, self.cash, entry_price, atr=atr)
        if qty <= 0:
            return

        notional = qty * entry_price
        entry_fee = notional * self.config.trading.commission_rate
        if self.cash < notional + entry_fee:
            return

        self.cash -= notional + entry_fee
        sl, tp, tr_sl = self.risk_manager.compute_exit_levels(entry_price, atr=atr)
        self.position = Position(
            symbol=self.config.trading.symbol,
            side="LONG",
            entry_time=timestamp_iso,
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
            "[PAPER BUY] %s | Fiyat=%.2f | Miktar=%.6f | SL=%.2f | TP=%.2f | Neden=%s",
            self.config.trading.symbol,
            entry_price,
            qty,
            sl,
            tp,
            reason,
        )

    def _close_virtual_position(self, market_price: float, exit_time_iso: str, exit_reason: str) -> None:
        if self.position is None:
            return
        exit_price = market_price * (1.0 - self.config.trading.slippage_rate)
        proceeds = self.position.quantity * exit_price
        exit_fee = proceeds * self.config.trading.commission_rate
        total_fee = self.position.entry_fee + exit_fee

        entry_cost = self.position.quantity * self.position.entry_price
        net_pnl = (proceeds - entry_cost) - total_fee
        pnl_pct = (net_pnl / (entry_cost + self.position.entry_fee)) * 100.0 if entry_cost > 0 else 0.0

        self.cash += proceeds - exit_fee
        trade = TradeRecord(
            timestamp=self.position.entry_time,
            exit_time=exit_time_iso,
            symbol=self.position.symbol,
            side=self.position.side,
            entry_price=round(self.position.entry_price, 4),
            exit_price=round(exit_price, 4),
            quantity=self.position.quantity,
            fee=round(total_fee, 4),
            pnl=round(net_pnl, 4),
            pnl_pct=round(pnl_pct, 4),
            stop_loss=round(self.position.stop_loss, 4),
            take_profit=round(self.position.take_profit, 4),
            signal_reason=self.position.signal_reason,
            exit_reason=exit_reason,
        )
        self.trades.append(trade)
        self.risk_manager.register_trade_result(net_pnl)
        logger.info(
            "[PAPER SELL] %s | Çıkış=%.2f | P/L=%.2f USDT (%.2f%%) | Yeni Nakit=%.2f | Neden=%s",
            self.position.symbol,
            exit_price,
            net_pnl,
            pnl_pct,
            self.cash,
            exit_reason,
        )
        self.position = None

    def run_live_stream(self) -> None:
        """Gerçek zamanlı Binance WebSocket akışını başlatır (PAPER_MODE)."""
        logger.info(
            "Paper trading canlı akışı başlatılıyor (%s %s | Strateji=%s)...",
            self.config.trading.symbol,
            self.config.trading.timeframe,
            self.config.strategy.strategy_name,
        )
        self.bootstrap_history()
        stream = BinanceKlineStream(
            symbol=self.config.trading.symbol,
            interval=self.config.trading.timeframe,
            on_closed_bar=self.on_closed_bar,
            rest_client=self.data_client,
        )
        try:
            stream.start()
        except KeyboardInterrupt:
            logger.info("Kullanıcı tarafından durduruldu; son durum kaydediliyor...")
            stream.stop()
            self._persist_state()
