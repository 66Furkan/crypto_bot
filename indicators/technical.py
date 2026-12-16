"""Look-ahead bias içermeyen (causal) teknik gösterge ve çoklu zaman dilimi (MTF) hesaplama modülü.

Tüm göstergeler yalnızca t anına kadar mevcut olan kapanmış mum verilerini kullanır.
Üst zaman dilimi (HTF) özellikleri `shift(1)` ile yalnızca bir önceki tamamen kapanmış
üst mumdan aktarılır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config.settings import IndicatorConfig

HTF_PANDAS_FREQ = {
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "6h": "6h",
    "12h": "12h",
    "1d": "1D",
}


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Üstel Hareketli Ortalama (EMA)."""
    if period <= 0:
        raise ValueError("EMA periyodu pozitif olmalıdır.")
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (Relative Strength Index)."""
    if period <= 0:
        raise ValueError("RSI periyodu pozitif olmalıdır.")
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD çizgisi, sinyal çizgisi ve histogramı döndürür."""
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    series: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Üst, Orta (SMA) ve Alt bantlarını döndürür."""
    mid = series.rolling(window=period, min_periods=period).mean()
    std = series.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Wilder's Average True Range (ATR)."""
    if period <= 0:
        raise ValueError("ATR periyodu pozitif olmalıdır.")
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def compute_adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Wilder's ADX, +DI ve -DI (trend gücü ve yönü, tamamen causal)."""
    if period <= 0:
        raise ValueError("ADX periyodu pozitif olmalıdır.")
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    atr = compute_atr(high, low, close, period).replace(0.0, np.nan)
    alpha = 1.0 / period
    smooth_plus = pd.Series(plus_dm, index=high.index).ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    smooth_minus = pd.Series(minus_dm, index=high.index).ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    plus_di = 100.0 * (smooth_plus / atr)
    minus_di = 100.0 * (smooth_minus / atr)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return adx, plus_di, minus_di


def compute_donchian_channels(
    high: pd.Series,
    low: pd.Series,
    entry_period: int = 20,
    exit_period: int = 10,
) -> tuple[pd.Series, pd.Series]:
    """Önceki N kapanmış mumun en yüksek ve en düşük kanallarını (shift(1) ile causal) döndürür."""
    donchian_high = high.shift(1).rolling(window=entry_period, min_periods=entry_period).max()
    donchian_low = low.shift(1).rolling(window=exit_period, min_periods=exit_period).min()
    return donchian_high, donchian_low


def add_higher_timeframe_features(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """Üst zaman dilimi (HTF) EMA ve ADX bilgilerini SIFIR look-ahead bias ile alt zaman dilimine ekler.

    Yalnızca tamamen kapanmış bir önceki HTF mumunun değerleri (`shift(1)`) kullanılır.
    """
    out = df.copy()
    if "timestamp" not in out.columns or len(out) < 10:
        out["htf_close"] = np.nan
        out["htf_ema_fast"] = np.nan
        out["htf_ema_slow"] = np.nan
        out["htf_adx"] = np.nan
        return out

    freq = HTF_PANDAS_FREQ.get(cfg.htf_timeframe.lower(), "4h")
    work = out[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)

    htf = (
        work.set_index("timestamp")
        .resample(freq, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
    )

    htf["htf_close"] = htf["close"]
    htf["htf_ema_fast"] = compute_ema(htf["close"], cfg.htf_ema_fast)
    htf["htf_ema_slow"] = compute_ema(htf["close"], cfg.htf_ema_slow)
    htf_adx, _, _ = compute_adx(htf["high"], htf["low"], htf["close"], cfg.adx_period)
    htf["htf_adx"] = htf_adx

    # KRİTİK LOOK-AHEAD KORUMASI:
    # `t` anındaki devam eden HTF mumunu değil, yalnızca bir önceki KAPANMIŞ HTF mumunu aktar!
    htf_closed = htf[["htf_close", "htf_ema_fast", "htf_ema_slow", "htf_adx"]].shift(1).reset_index()

    left = out.copy()
    left["_ts_merge"] = pd.to_datetime(left["timestamp"], utc=True)
    merged = pd.merge_asof(
        left.sort_values("_ts_merge"),
        htf_closed.sort_values("timestamp").rename(columns={"timestamp": "_ts_merge"}),
        on="_ts_merge",
        direction="backward",
    )
    merged = merged.drop(columns=["_ts_merge"]).reset_index(drop=True)
    return merged


def add_indicators(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """DataFrame üzerine yapılandırılmış tüm teknik göstergeleri ekler."""
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Eksik OHLCV kolonları: {sorted(missing)}")

    out = df.copy()
    out["ema_fast"] = compute_ema(out["close"], cfg.ema_fast)
    out["ema_mid"] = compute_ema(out["close"], cfg.ema_mid)
    out["ema_slow"] = compute_ema(out["close"], cfg.ema_slow)

    out["rsi"] = compute_rsi(out["close"], cfg.rsi_period)

    macd_line, macd_signal, macd_hist = compute_macd(
        out["close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal
    )
    out["macd"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist

    bb_upper, bb_mid, bb_lower = compute_bollinger_bands(
        out["close"], cfg.bb_period, cfg.bb_std
    )
    out["bb_upper"] = bb_upper
    out["bb_mid"] = bb_mid
    out["bb_lower"] = bb_lower

    out["volume_ma"] = out["volume"].rolling(
        window=cfg.volume_ma_period, min_periods=cfg.volume_ma_period
    ).mean()
    out["volume_ratio"] = out["volume"] / out["volume_ma"].replace(0.0, np.nan)

    out["atr"] = compute_atr(out["high"], out["low"], out["close"], cfg.atr_period)
    adx, plus_di, minus_di = compute_adx(out["high"], out["low"], out["close"], cfg.adx_period)
    out["adx"] = adx
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    donchian_high, donchian_low = compute_donchian_channels(
        out["high"], out["low"], cfg.donchian_entry_period, cfg.donchian_exit_period
    )
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low

    return out
