"""Merkezi yapılandırma yönetimi (.env destekli, dataclass tabanlı)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_list(key: str, default: List[str]) -> List[str]:
    raw = os.getenv(key)
    if raw is None or raw.strip() == "":
        return list(default)
    items = [item.strip().upper() for item in raw.split(",") if item.strip()]
    return items or list(default)


@dataclass
class IndicatorConfig:
    """Teknik gösterge ve çoklu zaman dilimi (MTF) parametreleri."""

    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    volume_ma_period: int = 20
    atr_period: int = 14
    adx_period: int = 14
    donchian_entry_period: int = 20
    donchian_exit_period: int = 10
    htf_timeframe: str = "4h"
    htf_ema_fast: int = 20
    htf_ema_slow: int = 50
    mtf_breakout_period: int = 10


@dataclass
class StrategyConfig:
    """Strateji filtresi parametreleri."""

    strategy_name: str = "breakout_atr"
    require_macro_trend: bool = True
    rsi_entry_min: float = 45.0
    rsi_entry_max: float = 70.0
    rsi_exit_overbought: float = 82.0
    require_macd_positive: bool = True
    require_above_bb_mid: bool = True
    bb_upper_buffer: float = 1.01
    volume_multiplier: float = 1.00
    min_filters_required: int = 4
    exit_on_ema_cross: bool = True
    exit_on_macd_bearish: bool = False
    pullback_rsi_min: float = 38.0
    pullback_rsi_max: float = 58.0
    pullback_ema_tolerance_pct: float = 0.015
    adx_threshold: float = 20.0


@dataclass
class RiskConfig:
    """Risk yönetimi limitleri (sabit/ATR stop + Breakeven + Cooldown + Portföy limiti)."""

    risk_per_trade_pct: float = 0.015
    stop_loss_pct: float = 0.035
    take_profit_pct: float = 0.10
    trailing_stop_pct: float = 0.045
    use_atr_stops: bool = True
    atr_stop_multiplier: float = 2.0
    atr_tp_multiplier: float = 0.0        # 0 -> TP sınırı yok, trend bitene kadar (trailing/donchian) kârı büyüt
    atr_trailing_multiplier: float = 2.5
    breakeven_trigger_atr: float = 1.8
    breakeven_buffer_pct: float = 0.0025
    max_open_positions: int = 1
    portfolio_max_open_positions: int = 3  # Çoklu coin portföyünde eşzamanlı maksimum pozisyon
    cooldown_bars: int = 3                 # Zararlı çıkıştan sonra aynı coinde bekleme (çift komisyonu önler)
    daily_max_loss_pct: float = 0.04
    max_consecutive_losses: int = 6
    min_notional_usdt: float = 10.0


@dataclass
class TradingConfig:
    """Genel işlem, backtest, portföy ve maliyet parametreleri."""

    symbol: str = "BTCUSDT"
    portfolio_symbols: List[str] = field(
        default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "LINKUSDT"]
    )
    timeframe: str = "1d"
    initial_balance: float = 10000.0
    position_size_pct: float = 0.30
    commission_rate: float = 0.001         # Standart %0.10 Binance spot komisyonu
    use_bnb_fee_discount: bool = False     # True -> %25 BNB indirimi (%0.075)
    prefer_limit_orders: bool = False      # Limit emir tercihi (daha düşük slippage)
    slippage_rate: float = 0.0005
    allow_short: bool = False

    @property
    def effective_commission_rate(self) -> float:
        """BNB indirimi açıksa %25 indirimli komisyon oranını döndürür."""
        return self.commission_rate * 0.75 if self.use_bnb_fee_discount else self.commission_rate

    @property
    def effective_slippage_rate(self) -> float:
        """Limit emir tercihinde daha düşük slippage varsayımı uygular."""
        return self.slippage_rate * 0.25 if self.prefer_limit_orders else self.slippage_rate


@dataclass
class ExecutionConfig:
    """Paper / Live çalışma modu ve Binance API yapılandırması."""

    paper_mode: bool = True
    live_mode: bool = False
    live_trading_confirm: str = "NO"
    binance_testnet: bool = True
    api_key: str = ""
    api_secret: str = ""
    max_retries: int = 5
    retry_backoff_sec: float = 1.5
    request_timeout_sec: int = 15

    @property
    def is_live_authorized(self) -> bool:
        return (
            self.live_mode is True
            and self.paper_mode is False
            and self.live_trading_confirm == "I_UNDERSTAND_REAL_MONEY_RISK"
            and bool(self.api_key)
            and bool(self.api_secret)
        )


@dataclass
class BotConfig:
    """Tüm bot yapılandırmasını bir araya getiren üst sınıf."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    log_level: str = "INFO"
    trading: TradingConfig = field(default_factory=TradingConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    @property
    def logs_dir(self) -> Path:
        path = self.project_root / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def reports_output_dir(self) -> Path:
        path = self.project_root / "reports" / "output"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def data_cache_dir(self) -> Path:
        path = self.project_root / "data" / "cache"
        path.mkdir(parents=True, exist_ok=True)
        return path


def load_config(env_path: Optional[Path] = None) -> BotConfig:
    """Yapılandırmayı .env dosyasından ve ortam değişkenlerinden yükler."""
    project_root = Path(__file__).resolve().parents[1]
    target_env = env_path or (project_root / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    paper_mode = _env_bool("PAPER_MODE", True)
    live_mode = _env_bool("LIVE_MODE", False)
    if not live_mode:
        paper_mode = True

    default_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "LINKUSDT"]

    return BotConfig(
        project_root=project_root,
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        trading=TradingConfig(
            symbol=os.getenv("SYMBOL", "BTCUSDT").upper(),
            portfolio_symbols=_env_list("PORTFOLIO_SYMBOLS", default_symbols),
            timeframe=os.getenv("TIMEFRAME", "1d"),
            initial_balance=_env_float("INITIAL_BALANCE", 10000.0),
            position_size_pct=_env_float("POSITION_SIZE_PCT", 0.30),
            commission_rate=_env_float("COMMISSION_RATE", 0.001),
            use_bnb_fee_discount=_env_bool("USE_BNB_FEE_DISCOUNT", False),
            prefer_limit_orders=_env_bool("PREFER_LIMIT_ORDERS", False),
            slippage_rate=_env_float("SLIPPAGE_RATE", 0.0005),
            allow_short=_env_bool("ALLOW_SHORT", False),
        ),
        indicators=IndicatorConfig(
            ema_fast=_env_int("EMA_FAST", 20),
            ema_mid=_env_int("EMA_MID", 50),
            ema_slow=_env_int("EMA_SLOW", 200),
            rsi_period=_env_int("RSI_PERIOD", 14),
            macd_fast=_env_int("MACD_FAST", 12),
            macd_slow=_env_int("MACD_SLOW", 26),
            macd_signal=_env_int("MACD_SIGNAL", 9),
            bb_period=_env_int("BB_PERIOD", 20),
            bb_std=_env_float("BB_STD", 2.0),
            volume_ma_period=_env_int("VOLUME_MA_PERIOD", 20),
            atr_period=_env_int("ATR_PERIOD", 14),
            adx_period=_env_int("ADX_PERIOD", 14),
            donchian_entry_period=_env_int("DONCHIAN_ENTRY_PERIOD", 20),
            donchian_exit_period=_env_int("DONCHIAN_EXIT_PERIOD", 10),
            htf_timeframe=os.getenv("HTF_TIMEFRAME", "4h").strip().lower(),
            htf_ema_fast=_env_int("HTF_EMA_FAST", 20),
            htf_ema_slow=_env_int("HTF_EMA_SLOW", 50),
            mtf_breakout_period=_env_int("MTF_BREAKOUT_PERIOD", 10),
        ),
        strategy=StrategyConfig(
            strategy_name=os.getenv("STRATEGY_NAME", "breakout_atr").strip().lower(),
            require_macro_trend=_env_bool("REQUIRE_MACRO_TREND", True),
            rsi_entry_min=_env_float("RSI_ENTRY_MIN", 45.0),
            rsi_entry_max=_env_float("RSI_ENTRY_MAX", 70.0),
            rsi_exit_overbought=_env_float("RSI_EXIT_OVERBOUGHT", 82.0),
            volume_multiplier=_env_float("VOLUME_MULTIPLIER", 1.00),
            exit_on_macd_bearish=_env_bool("EXIT_ON_MACD_BEARISH", False),
            pullback_rsi_min=_env_float("PULLBACK_RSI_MIN", 38.0),
            pullback_rsi_max=_env_float("PULLBACK_RSI_MAX", 58.0),
            adx_threshold=_env_float("ADX_THRESHOLD", 20.0),
        ),
        risk=RiskConfig(
            risk_per_trade_pct=_env_float("RISK_PER_TRADE_PCT", 0.015),
            stop_loss_pct=_env_float("STOP_LOSS_PCT", 0.035),
            take_profit_pct=_env_float("TAKE_PROFIT_PCT", 0.10),
            trailing_stop_pct=_env_float("TRAILING_STOP_PCT", 0.045),
            use_atr_stops=_env_bool("USE_ATR_STOPS", True),
            atr_stop_multiplier=_env_float("ATR_STOP_MULTIPLIER", 2.0),
            atr_tp_multiplier=_env_float("ATR_TP_MULTIPLIER", 0.0),
            atr_trailing_multiplier=_env_float("ATR_TRAILING_MULTIPLIER", 2.5),
            breakeven_trigger_atr=_env_float("BREAKEVEN_TRIGGER_ATR", 1.8),
            breakeven_buffer_pct=_env_float("BREAKEVEN_BUFFER_PCT", 0.0025),
            max_open_positions=_env_int("MAX_OPEN_POSITIONS", 1),
            portfolio_max_open_positions=_env_int("PORTFOLIO_MAX_OPEN_POSITIONS", 3),
            cooldown_bars=_env_int("COOLDOWN_BARS", 3),
            daily_max_loss_pct=_env_float("DAILY_MAX_LOSS_PCT", 0.04),
            max_consecutive_losses=_env_int("MAX_CONSECUTIVE_LOSSES", 6),
        ),
        execution=ExecutionConfig(
            paper_mode=paper_mode,
            live_mode=live_mode,
            live_trading_confirm=os.getenv("LIVE_TRADING_CONFIRM", "NO"),
            binance_testnet=_env_bool("BINANCE_TESTNET", True),
            api_key=os.getenv("BINANCE_API_KEY", ""),
            api_secret=os.getenv("BINANCE_API_SECRET", ""),
        ),
    )
