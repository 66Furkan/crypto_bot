"""Kombinasyon tabanlı çok faktörlü strateji motoru.

Filtreler:
1. Trend filtresi: EMA fast > EMA mid (ve opsiyonel olarak close > EMA slow)
2. Momentum filtresi: RSI hedef bölgede ve MACD pozitif/yükselişte
3. Hacim filtresi: Güncel hacim >= hacim ortalaması * çarpan
4. Volatilite / Bollinger filtresi: Fiyat orta bandın üzerinde ve aşırı taşmamış

Not: Sinyaller yalnızca mevcut kapanmış mumun verisiyle hesaplanır.
"""

from __future__ import annotations

import pandas as pd

from config.settings import IndicatorConfig, StrategyConfig
from indicators.technical import add_indicators
from strategy.base import BaseStrategy, SignalType


class MultiFactorStrategy(BaseStrategy):
    """Parametreleri config üzerinden tamamen özelleştirilebilen kombinasyon stratejisi."""

    def __init__(self, indicator_cfg: IndicatorConfig, strategy_cfg: StrategyConfig) -> None:
        self.indicator_cfg = indicator_cfg
        self.strategy_cfg = strategy_cfg

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Tüm veri çerçevesi için look-ahead olmadan BUY/SELL/HOLD sinyalleri üretir."""
        data = add_indicators(df, self.indicator_cfg)
        cfg = self.strategy_cfg

        # 1. Trend Filtresi
        trend_ok = data["ema_fast"] > data["ema_mid"]
        if cfg.require_macro_trend:
            trend_ok = trend_ok & (data["close"] > data["ema_slow"])

        # 2. Momentum Filtresi
        rsi_ok = (data["rsi"] >= cfg.rsi_entry_min) & (data["rsi"] <= cfg.rsi_entry_max)
        if cfg.require_macd_positive:
            macd_ok = (data["macd"] > data["macd_signal"]) & (data["macd_hist"] > 0)
        else:
            macd_ok = data["macd"] > data["macd_signal"]
        momentum_ok = rsi_ok & macd_ok

        # 3. Hacim Filtresi
        volume_ok = data["volume_ratio"] >= cfg.volume_multiplier

        # 4. Bollinger / Volatilite Filtresi
        bb_ok = data["close"] <= (data["bb_upper"] * cfg.bb_upper_buffer)
        if cfg.require_above_bb_mid:
            bb_ok = bb_ok & (data["close"] >= data["bb_mid"])

        data["filter_trend"] = trend_ok.fillna(False)
        data["filter_momentum"] = momentum_ok.fillna(False)
        data["filter_volume"] = volume_ok.fillna(False)
        data["filter_volatility"] = bb_ok.fillna(False)

        data["filter_score"] = (
            data["filter_trend"].astype(int)
            + data["filter_momentum"].astype(int)
            + data["filter_volume"].astype(int)
            + data["filter_volatility"].astype(int)
        )

        # Entry Koşulu: En az min_filters_required filtre sağlanmalı (ve trend zorunlu)
        entry_condition = (data["filter_score"] >= cfg.min_filters_required) & data["filter_trend"]

        # Exit Koşulu: Trend bozulması, aşırı alım RSI veya MACD negatif kesişim
        exit_conditions = pd.Series(False, index=data.index)
        if cfg.exit_on_ema_cross:
            exit_conditions = exit_conditions | (data["ema_fast"] < data["ema_mid"])
        if cfg.exit_on_macd_bearish:
            exit_conditions = exit_conditions | (
                (data["macd"] < data["macd_signal"]) & (data["macd_hist"] < 0)
            )
        exit_conditions = exit_conditions | (data["rsi"] >= cfg.rsi_exit_overbought)

        # Yeterli ısınma (warm-up) verisi olmayan satırları HOLD bırak
        ready = data[["ema_fast", "ema_mid", "ema_slow", "rsi", "macd_signal", "bb_mid", "volume_ma"]].notna().all(axis=1)

        signals = pd.Series(SignalType.HOLD.value, index=data.index)
        signals = signals.where(~(ready & entry_condition), SignalType.BUY.value)
        signals = signals.where(~(ready & ~entry_condition & exit_conditions), SignalType.SELL.value)
        data["signal"] = signals

        # İnsan okunabilir sinyal açıklaması
        reasons = []
        for idx, row in data.iterrows():
            sig = row["signal"]
            if sig == SignalType.BUY.value:
                active = []
                if row["filter_trend"]:
                    active.append("Trend(EMA)")
                if row["filter_momentum"]:
                    active.append(f"Momentum(RSI={row['rsi']:.1f},MACD+)")
                if row["filter_volume"]:
                    active.append(f"Vol({row['volume_ratio']:.2f}x)")
                if row["filter_volatility"]:
                    active.append("BB_OK")
                reasons.append(" + ".join(active))
            elif sig == SignalType.SELL.value:
                causes = []
                if cfg.exit_on_ema_cross and pd.notna(row["ema_fast"]) and row["ema_fast"] < row["ema_mid"]:
                    causes.append("EMA_Bearish")
                if cfg.exit_on_macd_bearish and pd.notna(row["macd"]) and row["macd"] < row["macd_signal"]:
                    causes.append("MACD_Bearish")
                if pd.notna(row["rsi"]) and row["rsi"] >= cfg.rsi_exit_overbought:
                    causes.append(f"RSI_Overbought({row['rsi']:.1f})")
                reasons.append(" | ".join(causes) if causes else "Exit_Rule")
            else:
                reasons.append("")

        data["signal_reason"] = reasons
        return data

    def evaluate_latest_closed_bar(self, df: pd.DataFrame) -> dict:
        """Gerçek zamanlı paper/live çalışma için yalnızca son kapanmış mumu değerlendirir."""
        enriched = self.generate_signals(df)
        last = enriched.iloc[-1]
        return {
            "timestamp": last["timestamp"],
            "close": float(last["close"]),
            "signal": str(last["signal"]),
            "signal_reason": str(last["signal_reason"]),
            "indicators": {
                "ema_fast": float(last["ema_fast"]) if pd.notna(last["ema_fast"]) else None,
                "ema_mid": float(last["ema_mid"]) if pd.notna(last["ema_mid"]) else None,
                "ema_slow": float(last["ema_slow"]) if pd.notna(last["ema_slow"]) else None,
                "rsi": float(last["rsi"]) if pd.notna(last["rsi"]) else None,
                "macd": float(last["macd"]) if pd.notna(last["macd"]) else None,
                "macd_signal": float(last["macd_signal"]) if pd.notna(last["macd_signal"]) else None,
                "bb_upper": float(last["bb_upper"]) if pd.notna(last["bb_upper"]) else None,
                "bb_mid": float(last["bb_mid"]) if pd.notna(last["bb_mid"]) else None,
                "bb_lower": float(last["bb_lower"]) if pd.notna(last["bb_lower"]) else None,
                "volume_ratio": float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else None,
            },
        }
