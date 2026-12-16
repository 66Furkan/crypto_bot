"""Trend içi geri çekilme (Pullback) + ATR destekli strateji.

Amaç: Tepe kovalamak yerine ana yükseliş trendinde (EMA 50 > EMA 200) fiyatın
kısa vadeli ortalamaya (EMA 20) geri çekilip yeşil mumla tepki verdiği noktalardan giriş yapmak.
"""

from __future__ import annotations

import pandas as pd

from config.settings import IndicatorConfig, StrategyConfig
from indicators.technical import add_indicators
from strategy.base import BaseStrategy, SignalType


class PullbackATRStrategy(BaseStrategy):
    """Ana trend yukarıyken geri çekilme (pullback) ve toparlanma onayıyla alım yapar."""

    def __init__(self, indicator_cfg: IndicatorConfig, strategy_cfg: StrategyConfig) -> None:
        self.indicator_cfg = indicator_cfg
        self.strategy_cfg = strategy_cfg

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        data = add_indicators(df, self.indicator_cfg)
        cfg = self.strategy_cfg

        # 1. Makro Trend Filtresi: EMA mid > EMA slow ve fiyat EMA slow üzerinde
        macro_up = (data["ema_mid"] > data["ema_slow"]) & (data["close"] > data["ema_slow"])
        if not cfg.require_macro_trend:
            macro_up = data["ema_fast"] > data["ema_mid"]

        # 2. Geri çekilme (Pullback) + Tepki Mumu:
        # Mevcut veya bir önceki mum EMA_fast civarına değmiş olmalı, mevcut mum ise EMA_fast üstünde yeşil kapanmalı
        tol = cfg.pullback_ema_tolerance_pct
        touched_ema = (
            (data["low"] <= data["ema_fast"] * (1.0 + tol))
            | (data["low"].shift(1) <= data["ema_fast"].shift(1) * (1.0 + tol))
        )
        rebound_candle = (data["close"] > data["open"]) & (data["close"] > data["ema_fast"])

        # 3. Momentum Toparlanması: RSI orta/geri çekilme bandında ve bir önceki muma göre yükseliyor
        rsi_rebound = (
            (data["rsi"] >= cfg.pullback_rsi_min)
            & (data["rsi"] <= cfg.pullback_rsi_max)
            & (data["rsi"] > data["rsi"].shift(1))
        )

        # 4. Hacim Filtresi
        vol_ok = data["volume_ratio"] >= max(0.85, cfg.volume_multiplier * 0.9)

        entry_condition = macro_up & touched_ema & rebound_candle & rsi_rebound & vol_ok

        # Çıkış: Yalnızca ana trend kırıldığında (EMA fast < EMA mid ve fiyat EMA mid altında)
        # Diğer çıkışlar RiskManager'daki ATR Stop-Loss / Trailing Stop / Take-Profit ile yönetilir.
        exit_condition = (data["ema_fast"] < data["ema_mid"]) & (data["close"] < data["ema_mid"])

        ready = data[["ema_fast", "ema_mid", "ema_slow", "rsi", "atr", "volume_ma"]].notna().all(axis=1)

        signals = pd.Series(SignalType.HOLD.value, index=data.index)
        signals = signals.where(~(ready & entry_condition), SignalType.BUY.value)
        signals = signals.where(~(ready & ~entry_condition & exit_condition), SignalType.SELL.value)
        data["signal"] = signals

        reasons = []
        for _, row in data.iterrows():
            if row["signal"] == SignalType.BUY.value:
                reasons.append(
                    f"Pullback_EMA + Rebound(RSI={row['rsi']:.1f}) + Vol({row['volume_ratio']:.2f}x)"
                )
            elif row["signal"] == SignalType.SELL.value:
                reasons.append("Trend_Break(EMA_Fast<EMA_Mid)")
            else:
                reasons.append("")
        data["signal_reason"] = reasons
        return data

    def evaluate_latest_closed_bar(self, df: pd.DataFrame) -> dict:
        enriched = self.generate_signals(df)
        last = enriched.iloc[-1]
        return {
            "timestamp": last["timestamp"],
            "close": float(last["close"]),
            "atr": float(last["atr"]) if pd.notna(last["atr"]) else None,
            "signal": str(last["signal"]),
            "signal_reason": str(last["signal_reason"]),
        }
