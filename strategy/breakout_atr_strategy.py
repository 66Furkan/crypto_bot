"""Donchian Kırılım (Breakout) + ATR Trailing Stop trend-takip stratejisi.

Kripto 4h / 1d zaman dilimlerinde az parametreli ve overfitting direnci yüksek
klasik trend-takip mantığı:
- Entry: Fiyat son N mumun en yüksek seviyesini (donchian_high) hacim ve makro trend onayıyla kırar.
- Exit: Fiyat son M mumun en düşük seviyesinin (donchian_low) altına sarkar veya ATR stop/trailing stop tetiklenir.
"""

from __future__ import annotations

import pandas as pd

from config.settings import IndicatorConfig, StrategyConfig
from indicators.technical import add_indicators
from strategy.base import BaseStrategy, SignalType


class BreakoutATRStrategy(BaseStrategy):
    """Kırılım tabanlı trend takip stratejisi (look-ahead bias olmadan)."""

    def __init__(self, indicator_cfg: IndicatorConfig, strategy_cfg: StrategyConfig) -> None:
        self.indicator_cfg = indicator_cfg
        self.strategy_cfg = strategy_cfg

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        data = add_indicators(df, self.indicator_cfg)
        cfg = self.strategy_cfg

        # 1. Makro Trend Filtresi
        macro_ok = data["close"] > data["ema_slow"]
        if not cfg.require_macro_trend:
            macro_ok = data["ema_fast"] > data["ema_mid"]

        # 2. Donchian Kırılımı (önceki N mumun zirvesinin üzerinde kapanış)
        breakout_up = data["close"] > data["donchian_high"]

        # 3. Hacim ve Momentum Onayı
        vol_ok = data["volume_ratio"] >= cfg.volume_multiplier
        rsi_ok = (data["rsi"] >= 50.0) & (data["rsi"] <= cfg.rsi_exit_overbought)

        entry_condition = macro_ok & breakout_up & vol_ok & rsi_ok

        # Çıkış: Fiyat alt Donchian kanalının altına inerse (veya ATR stop/trailing stop)
        exit_condition = data["close"] < data["donchian_low"]

        ready = data[["ema_slow", "donchian_high", "donchian_low", "atr", "rsi", "volume_ma"]].notna().all(axis=1)

        signals = pd.Series(SignalType.HOLD.value, index=data.index)
        signals = signals.where(~(ready & entry_condition), SignalType.BUY.value)
        signals = signals.where(~(ready & ~entry_condition & exit_condition), SignalType.SELL.value)
        data["signal"] = signals

        reasons = []
        for _, row in data.iterrows():
            if row["signal"] == SignalType.BUY.value:
                reasons.append(
                    f"Donchian_Breakout + MacroTrend + Vol({row['volume_ratio']:.2f}x) + RSI({row['rsi']:.1f})"
                )
            elif row["signal"] == SignalType.SELL.value:
                reasons.append("Donchian_Lower_Break")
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
