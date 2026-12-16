"""Teknik göstergeler (EMA, RSI, MACD, BB, ATR, ADX, Donchian, MTF) ve look-ahead bias koruması testleri."""

import unittest

import numpy as np
import pandas as pd

from config.settings import IndicatorConfig
from data.synthetic_data import generate_synthetic_ohlcv
from indicators.technical import (
    add_higher_timeframe_features,
    add_indicators,
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
)


class TestTechnicalIndicators(unittest.TestCase):
    def setUp(self) -> None:
        self.df = generate_synthetic_ohlcv(num_bars=400, freq="1h", seed=7)
        self.cfg = IndicatorConfig()

    def test_add_indicators_columns_present(self) -> None:
        enriched = add_indicators(self.df, self.cfg)
        expected = {
            "ema_fast", "ema_mid", "ema_slow",
            "rsi", "macd", "macd_signal", "macd_hist",
            "bb_upper", "bb_mid", "bb_lower",
            "volume_ma", "volume_ratio",
            "atr", "adx", "plus_di", "minus_di",
            "donchian_high", "donchian_low",
        }
        self.assertTrue(expected.issubset(set(enriched.columns)))

    def test_rsi_bounds(self) -> None:
        rsi = compute_rsi(self.df["close"], 14).dropna()
        self.assertTrue((rsi >= 0.0).all() and (rsi <= 100.0).all())

    def test_bollinger_band_order(self) -> None:
        upper, mid, lower = compute_bollinger_bands(self.df["close"], 20, 2.0)
        valid = upper.notna() & mid.notna() & lower.notna()
        self.assertTrue((upper[valid] >= mid[valid]).all())
        self.assertTrue((mid[valid] >= lower[valid]).all())

    def test_no_look_ahead_bias_in_indicators_and_mtf(self) -> None:
        """Gelecekteki mumların değiştirilmesi geçmişteki gösterge ve HTF değerlerini ASLA etkilememelidir."""
        full = add_higher_timeframe_features(add_indicators(self.df, self.cfg), self.cfg)

        mutated_df = self.df.copy()
        cutoff = 300
        mutated_df.loc[cutoff:, "high"] *= 3.5
        mutated_df.loc[cutoff:, "low"] *= 0.5
        mutated_df.loc[cutoff:, "close"] *= 3.5
        mutated_df.loc[cutoff:, "volume"] *= 10.0
        mutated = add_higher_timeframe_features(add_indicators(mutated_df, self.cfg), self.cfg)

        cols_to_check = [
            "ema_fast", "ema_mid", "ema_slow", "rsi", "macd",
            "bb_upper", "volume_ma", "atr", "adx",
            "donchian_high", "donchian_low",
            "htf_close", "htf_ema_fast", "htf_ema_slow", "htf_adx",
        ]
        for col in cols_to_check:
            left = full.loc[: cutoff - 1, col]
            right = mutated.loc[: cutoff - 1, col]
            pd.testing.assert_series_equal(left, right, check_names=False)

    def test_macd_histogram_equals_difference(self) -> None:
        macd, signal, hist = compute_macd(self.df["close"])
        valid = hist.notna()
        np.testing.assert_allclose(hist[valid], (macd - signal)[valid], rtol=1e-9, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
