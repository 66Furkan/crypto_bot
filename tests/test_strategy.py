"""Tüm stratejiler (multi_factor, pullback_atr, breakout_atr) için unit testler."""

import unittest

from config.settings import IndicatorConfig, StrategyConfig
from data.synthetic_data import generate_synthetic_ohlcv
from strategy.base import SignalType
from strategy.factory import AVAILABLE_STRATEGIES, create_strategy
from strategy.multi_factor_strategy import MultiFactorStrategy


class TestStrategies(unittest.TestCase):
    def setUp(self) -> None:
        self.df = generate_synthetic_ohlcv(num_bars=400, seed=11)

    def test_all_registered_strategies_generate_valid_signals(self) -> None:
        valid = {SignalType.BUY.value, SignalType.SELL.value, SignalType.HOLD.value}
        for name in AVAILABLE_STRATEGIES:
            strategy = create_strategy(name, IndicatorConfig(), StrategyConfig())
            out = strategy.generate_signals(self.df)
            self.assertTrue(set(out["signal"].unique()).issubset(valid), f"Geçersiz sinyal: {name}")
            # İlk 199 satırda EMA 200 hazır değil -> HOLD olmalı
            self.assertTrue((out.loc[:198, "signal"] == SignalType.HOLD.value).all(), f"Warmup ihlali: {name}")

    def test_parameter_flexibility_changes_filter_behavior(self) -> None:
        strict = MultiFactorStrategy(
            IndicatorConfig(),
            StrategyConfig(min_filters_required=4, volume_multiplier=2.5),
        ).generate_signals(self.df)
        relaxed = MultiFactorStrategy(
            IndicatorConfig(),
            StrategyConfig(min_filters_required=2, volume_multiplier=0.5, require_macro_trend=False),
        ).generate_signals(self.df)

        strict_buys = int((strict["signal"] == SignalType.BUY.value).sum())
        relaxed_buys = int((relaxed["signal"] == SignalType.BUY.value).sum())
        self.assertGreaterEqual(relaxed_buys, strict_buys)


if __name__ == "__main__":
    unittest.main()
