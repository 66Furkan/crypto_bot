"""Çevrimdışı testler ve demo backtestleri için gerçekçi sentetik OHLCV üreteci."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_ohlcv(
    num_bars: int = 1500,
    start_price: float = 40000.0,
    freq: str = "1h",
    seed: int = 42,
) -> pd.DataFrame:
    """Trend, yatay piyasa ve volatilite rejimleri içeren sentetik kripto OHLCV verisi üretir."""
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2025-01-01", periods=num_bars, freq=freq, tz="UTC")

    # Rejim değişimleri (yükseliş, konsolidasyon, düşüş, toparlanma)
    regime_drift = np.zeros(num_bars)
    quarter = max(1, num_bars // 4)
    regime_drift[:quarter] = 0.00045
    regime_drift[quarter : 2 * quarter] = -0.00025
    regime_drift[2 * quarter : 3 * quarter] = 0.00055
    regime_drift[3 * quarter :] = 0.00015

    # Periyodik salınım + rastgele gürültü
    wave = 0.0008 * np.sin(np.linspace(0, 14 * np.pi, num_bars))
    noise = rng.normal(0.0, 0.0085, size=num_bars)
    log_returns = regime_drift + wave + noise

    closes = start_price * np.exp(np.cumsum(log_returns))
    opens = np.concatenate([[start_price], closes[:-1]])

    intrabar_spread = np.abs(rng.normal(0.004, 0.003, size=num_bars))
    highs = np.maximum(opens, closes) * (1.0 + intrabar_spread)
    lows = np.minimum(opens, closes) * (1.0 - intrabar_spread)

    # Hacim büyük fiyat hareketlerinde artış gösterir
    base_volume = rng.lognormal(mean=4.8, sigma=0.45, size=num_bars)
    momentum_boost = 1.0 + 35.0 * np.abs(log_returns)
    volumes = base_volume * momentum_boost

    close_times = timestamps + pd.to_timedelta(freq) - pd.Timedelta(milliseconds=1)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": np.round(volumes, 4),
            "close_time": close_times,
        }
    )
