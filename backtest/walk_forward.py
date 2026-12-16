"""Overfitting'i önlemek için Train/Test bölünmesi ve Walk-Forward Validation modülü."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import List, Optional, Sequence

import pandas as pd

from backtest.engine import BacktestEngine, BacktestResult
from config.settings import BotConfig
from strategy.factory import create_strategy


@dataclass
class WalkForwardWindowResult:
    """Tek bir walk-forward penceresinin eğitim ve görülmemiş test sonuçları."""

    window_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict
    train_roi_pct: float
    test_roi_pct: float
    test_sharpe: float
    test_trades: int
    test_max_drawdown_pct: float


def train_test_split_backtest(
    df: pd.DataFrame,
    config: BotConfig,
    train_ratio: float = 0.70,
    strategy_name: Optional[str] = None,
) -> tuple[BacktestResult, BacktestResult]:
    """Veriyi kronolojik olarak eğitim (%70) ve test (%30) dönemlerine ayırıp backtest çalıştırır."""
    if not (0.2 <= train_ratio <= 0.9):
        raise ValueError("train_ratio 0.2 ile 0.9 arasında olmalıdır.")

    strat_key = strategy_name or config.strategy.strategy_name
    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    train_engine = BacktestEngine(config, create_strategy(strat_key, config.indicators, config.strategy))
    test_engine = BacktestEngine(config, create_strategy(strat_key, config.indicators, config.strategy))
    return train_engine.run(train_df), test_engine.run(test_df)


def _default_param_grid(strategy_name: str) -> list[dict]:
    """Overfitting riskini düşük tutmak için stratejiye özel dar ve anlamlı parametre seti."""
    if strategy_name == "mtf_precision":
        return [
            {"adx_threshold": 18.0, "mtf_breakout_period": 8, "atr_trailing_multiplier": 2.0},
            {"adx_threshold": 20.0, "mtf_breakout_period": 10, "atr_trailing_multiplier": 2.2},
            {"adx_threshold": 22.0, "mtf_breakout_period": 12, "atr_trailing_multiplier": 2.5},
        ]
    if strategy_name == "breakout_atr":
        return [
            {"donchian_entry_period": 20, "donchian_exit_period": 10, "atr_trailing_multiplier": 2.5},
            {"donchian_entry_period": 20, "donchian_exit_period": 10, "atr_trailing_multiplier": 3.0},
            {"donchian_entry_period": 30, "donchian_exit_period": 15, "atr_trailing_multiplier": 2.8},
            {"donchian_entry_period": 15, "donchian_exit_period": 8, "atr_trailing_multiplier": 2.5},
        ]
    if strategy_name == "pullback_atr":
        return [
            {"pullback_rsi_min": 38.0, "pullback_rsi_max": 58.0, "atr_stop_multiplier": 2.0},
            {"pullback_rsi_min": 40.0, "pullback_rsi_max": 60.0, "atr_stop_multiplier": 2.5},
            {"pullback_rsi_min": 35.0, "pullback_rsi_max": 55.0, "atr_stop_multiplier": 2.0},
        ]
    return [
        {"rsi_entry_min": 45.0, "volume_multiplier": 1.00, "min_filters_required": 3},
        {"rsi_entry_min": 45.0, "volume_multiplier": 1.10, "min_filters_required": 4},
        {"rsi_entry_min": 50.0, "volume_multiplier": 1.00, "min_filters_required": 3},
    ]


def run_walk_forward_validation(
    df: pd.DataFrame,
    base_config: BotConfig,
    param_grid: Sequence[dict] | None = None,
    n_splits: int = 3,
    train_bars: int = 700,
    test_bars: int = 300,
    strategy_name: Optional[str] = None,
) -> List[WalkForwardWindowResult]:
    """Kayan pencereli (rolling) Walk-Forward doğrulaması yapar."""
    strat_key = strategy_name or base_config.strategy.strategy_name
    if param_grid is None:
        param_grid = _default_param_grid(strat_key)

    total_bars = len(df)
    if total_bars < train_bars + test_bars:
        train_bars = int(total_bars * 0.6)
        test_bars = max(50, (total_bars - train_bars) // max(1, n_splits))

    results: List[WalkForwardWindowResult] = []
    start = 0
    for window_idx in range(1, n_splits + 1):
        train_end = start + train_bars
        test_end = min(total_bars, train_end + test_bars)
        if test_end - train_end < 50:
            break

        train_slice = df.iloc[start:train_end].reset_index(drop=True)
        test_slice = df.iloc[train_end:test_end].reset_index(drop=True)

        best_score = -float("inf")
        best_params = dict(param_grid[0])
        best_train_roi = 0.0

        for candidate in param_grid:
            cfg = copy.deepcopy(base_config)
            for key, value in candidate.items():
                if hasattr(cfg.strategy, key):
                    setattr(cfg.strategy, key, value)
                elif hasattr(cfg.indicators, key):
                    setattr(cfg.indicators, key, value)
                elif hasattr(cfg.risk, key):
                    setattr(cfg.risk, key, value)

            res = BacktestEngine(cfg, create_strategy(strat_key, cfg.indicators, cfg.strategy)).run(train_slice)
            score = res.metrics["sharpe_ratio"] - (0.05 * res.metrics["max_drawdown_pct"])
            if res.metrics["total_trades"] < 2:
                score -= 2.0

            if score > best_score:
                best_score = score
                best_params = dict(candidate)
                best_train_roi = float(res.metrics["roi_pct"])

        test_cfg = copy.deepcopy(base_config)
        for key, value in best_params.items():
            if hasattr(test_cfg.strategy, key):
                setattr(test_cfg.strategy, key, value)
            elif hasattr(test_cfg.indicators, key):
                setattr(test_cfg.indicators, key, value)
            elif hasattr(test_cfg.risk, key):
                setattr(test_cfg.risk, key, value)

        test_res = BacktestEngine(
            test_cfg, create_strategy(strat_key, test_cfg.indicators, test_cfg.strategy)
        ).run(test_slice)

        results.append(
            WalkForwardWindowResult(
                window_index=window_idx,
                train_start=str(train_slice["timestamp"].iloc[0]),
                train_end=str(train_slice["timestamp"].iloc[-1]),
                test_start=str(test_slice["timestamp"].iloc[0]),
                test_end=str(test_slice["timestamp"].iloc[-1]),
                best_params=best_params,
                train_roi_pct=round(best_train_roi, 2),
                test_roi_pct=float(test_res.metrics["roi_pct"]),
                test_sharpe=float(test_res.metrics["sharpe_ratio"]),
                test_trades=int(test_res.metrics["total_trades"]),
                test_max_drawdown_pct=float(test_res.metrics["max_drawdown_pct"]),
            )
        )
        start += test_bars

    return results
