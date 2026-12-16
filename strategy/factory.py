"""Strateji fabrikası (isimle strateji seçimi ve kıyaslama desteği)."""

from __future__ import annotations

from config.settings import IndicatorConfig, StrategyConfig
from strategy.base import BaseStrategy
from strategy.breakout_atr_strategy import BreakoutATRStrategy
from strategy.mtf_precision_strategy import MTFPrecisionStrategy
from strategy.multi_factor_strategy import MultiFactorStrategy
from strategy.pullback_atr_strategy import PullbackATRStrategy

AVAILABLE_STRATEGIES = ("multi_factor", "pullback_atr", "breakout_atr", "mtf_precision")


def create_strategy(
    name: str,
    indicator_cfg: IndicatorConfig,
    strategy_cfg: StrategyConfig,
) -> BaseStrategy:
    key = name.strip().lower()
    if key == "multi_factor":
        return MultiFactorStrategy(indicator_cfg, strategy_cfg)
    if key == "pullback_atr":
        return PullbackATRStrategy(indicator_cfg, strategy_cfg)
    if key == "breakout_atr":
        return BreakoutATRStrategy(indicator_cfg, strategy_cfg)
    if key == "mtf_precision":
        return MTFPrecisionStrategy(indicator_cfg, strategy_cfg)
    raise ValueError(f"Bilinmeyen strateji: {name}. Seçenekler: {AVAILABLE_STRATEGIES}")
