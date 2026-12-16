"""Çoklu Zaman Dilimi (MTF) + ADX Yatay Piyasa Filtreli Hassas Strateji (`mtf_precision`).

Mimari (Sıfır Look-Ahead Bias):
1. Üst Zaman Dilimi (HTF - varsayılan 4h):
   - Yalnızca tamamen kapanmış önceki HTF mumuna bakarak ana trendin yukarı olduğunu
     (`htf_ema_fast > htf_ema_slow` ve `htf_close > htf_ema_fast`) ve piyasanın yatay
     olmadığını (`htf_adx >= adx_threshold`) doğrular.
2. Alt Zaman Dilimi (LTF - ör. 1h):
   - Erken ve hassas giriş için iki yüksek kaliteli tetikleyiciden birini arar:
     a) Hızlı konsolidasyon kırılımı (son `mtf_breakout_period` mumun zirvesini hacimle kırma)
     b) Trend içi erken pullback tepkisi (EMA 20 civarından yeşil kapanış + RSI/MACD dönüşü)
3. Çıkış:
   - HTF trend bozulması veya LTF momentum kırılması; kâr koruma ise RiskManager'daki
     ATR Stop-Loss + Breakeven + ATR Trailing Stop ile yönetilir.
"""

from __future__ import annotations

import pandas as pd

from config.settings import IndicatorConfig, StrategyConfig
from indicators.technical import add_higher_timeframe_features, add_indicators
from strategy.base import BaseStrategy, SignalType


class MTFPrecisionStrategy(BaseStrategy):
    """Üst zaman dilimi yön filtresi + ADX + alt zaman dilimi erken/hassas giriş stratejisi."""

    def __init__(self, indicator_cfg: IndicatorConfig, strategy_cfg: StrategyConfig) -> None:
        self.indicator_cfg = indicator_cfg
        self.strategy_cfg = strategy_cfg

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        data = add_indicators(df, self.indicator_cfg)
        data = add_higher_timeframe_features(data, self.indicator_cfg)
        cfg = self.strategy_cfg
        ind_cfg = self.indicator_cfg

        # 1. Üst Zaman Dilimi (HTF) Trend + ADX Yatay Piyasa Filtresi
        htf_trend_ok = (
            (data["htf_ema_fast"] > data["htf_ema_slow"])
            & (data["htf_close"] > data["htf_ema_fast"])
            & (data["htf_adx"] >= cfg.adx_threshold)
        )

        # 2. Alt Zaman Dilimi (LTF) Yön ve Trend Gücü
        ltf_trend_ok = (data["ema_fast"] > data["ema_mid"]) & (data["plus_di"] > data["minus_di"])
        ltf_adx_ok = data["adx"] >= max(15.0, cfg.adx_threshold - 3.0)

        # 3a. Erken Hızlı Kırılım (kısa konsolidasyon çıkışı)
        fast_high = data["high"].shift(1).rolling(
            window=ind_cfg.mtf_breakout_period,
            min_periods=ind_cfg.mtf_breakout_period,
        ).max()
        fast_breakout = (
            (data["close"] > fast_high)
            & (data["volume_ratio"] >= cfg.volume_multiplier)
            & (data["rsi"] >= 50.0)
            & (data["rsi"] <= 74.0)
        )

        # 3b. Trend İçi Erken Pullback Dönüşü
        tol = cfg.pullback_ema_tolerance_pct
        near_ema = (
            (data["low"] <= data["ema_fast"] * (1.0 + tol))
            | (data["low"].shift(1) <= data["ema_fast"].shift(1) * (1.0 + tol))
        )
        early_pullback = (
            near_ema
            & (data["close"] > data["open"])
            & (data["close"] > data["ema_fast"])
            & (data["rsi"] >= 44.0)
            & (data["rsi"] <= 64.0)
            & (data["rsi"] > data["rsi"].shift(1))
            & (data["macd_hist"] > data["macd_hist"].shift(1))
            & (data["volume_ratio"] >= max(0.9, cfg.volume_multiplier * 0.9))
        )

        entry_condition = htf_trend_ok & ltf_trend_ok & ltf_adx_ok & (fast_breakout | early_pullback)

        # Çıkış: Üst zaman dilimi trendi dönerse veya alt zaman diliminde trend + momentum birlikte kırılırsa
        htf_bearish = data["htf_ema_fast"] < data["htf_ema_slow"]
        ltf_bearish = (data["ema_fast"] < data["ema_mid"]) & (data["close"] < data["ema_mid"]) & (data["macd_hist"] < 0)
        exit_condition = htf_bearish | ltf_bearish

        ready = data[
            ["ema_fast", "ema_mid", "ema_slow", "rsi", "atr", "adx", "htf_ema_fast", "htf_ema_slow", "htf_adx"]
        ].notna().all(axis=1)

        signals = pd.Series(SignalType.HOLD.value, index=data.index)
        signals = signals.where(~(ready & entry_condition), SignalType.BUY.value)
        signals = signals.where(~(ready & ~entry_condition & exit_condition), SignalType.SELL.value)
        data["signal"] = signals

        reasons = []
        for idx, row in data.iterrows():
            if row["signal"] == SignalType.BUY.value:
                trigger = "FastBreakout" if bool(fast_breakout.iloc[idx]) else "EarlyPullback"
                reasons.append(
                    f"MTF({ind_cfg.htf_timeframe},ADX={row['htf_adx']:.1f}) + {trigger}(RSI={row['rsi']:.1f},Vol={row['volume_ratio']:.2f}x)"
                )
            elif row["signal"] == SignalType.SELL.value:
                cause = "HTF_Trend_Break" if bool(htf_bearish.iloc[idx]) else "LTF_Trend_Break"
                reasons.append(cause)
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
