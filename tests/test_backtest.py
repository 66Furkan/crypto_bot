"""Backtest motoru, look-ahead koruması, walk-forward ve paper state persistence testleri."""

import tempfile
import unittest
from pathlib import Path

from backtest.engine import BacktestEngine
from backtest.walk_forward import run_walk_forward_validation, train_test_split_backtest
from config.settings import BotConfig
from data.synthetic_data import generate_synthetic_ohlcv
from paper_trading.engine import PaperTradingEngine
from strategy.multi_factor_strategy import MultiFactorStrategy


class TestBacktestAndPaperTrading(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BotConfig()
        self.config.strategy.min_filters_required = 3
        self.config.strategy.volume_multiplier = 1.0
        self.df = generate_synthetic_ohlcv(num_bars=900, seed=42)

    def test_backtest_produces_all_required_metrics(self) -> None:
        strategy = MultiFactorStrategy(self.config.indicators, self.config.strategy)
        result = BacktestEngine(self.config, strategy).run(self.df)

        required_keys = {
            "initial_balance", "final_balance", "net_pnl", "roi_pct",
            "total_trades", "win_rate_pct", "avg_win", "avg_loss",
            "profit_factor", "max_drawdown_pct", "sharpe_ratio",
            "max_win_streak", "max_loss_streak", "total_fees",
        }
        self.assertTrue(required_keys.issubset(set(result.metrics.keys())))
        self.assertEqual(result.metrics["initial_balance"], 10000.0)
        self.assertGreater(len(result.equity_curve), 0)

    def test_train_test_split_and_walk_forward(self) -> None:
        train_res, test_res = train_test_split_backtest(self.df, self.config, train_ratio=0.7)
        self.assertEqual(train_res.metrics["initial_balance"], 10000.0)
        self.assertEqual(test_res.metrics["initial_balance"], 10000.0)

        wf_results = run_walk_forward_validation(
            self.df, self.config, n_splits=2, train_bars=400, test_bars=200
        )
        self.assertGreaterEqual(len(wf_results), 1)

    def test_paper_trading_persists_state_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "paper_state.json"
            strategy = MultiFactorStrategy(self.config.indicators, self.config.strategy)

            engine1 = PaperTradingEngine(self.config, strategy, state_file=state_path)
            engine1.bootstrap_history(initial_df=self.df.iloc[:260])
            for idx in range(260, 320):
                engine1.on_closed_bar(self.df.iloc[idx].to_dict())

            saved_cash = engine1.cash
            saved_trades_count = len(engine1.trades)

            # Yeniden başlatma simülasyonu
            engine2 = PaperTradingEngine(self.config, strategy, state_file=state_path)
            self.assertAlmostEqual(engine2.cash, saved_cash, places=4)
            self.assertEqual(len(engine2.trades), saved_trades_count)


if __name__ == "__main__":
    unittest.main()
