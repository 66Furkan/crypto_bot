"""Çoklu coin portföy backtesti, cooldown filtresi ve BNB komisyon indirimi testleri."""

import unittest

from backtest.portfolio_engine import PortfolioBacktestEngine
from config.settings import BotConfig
from data.synthetic_data import generate_synthetic_ohlcv


class TestPortfolioEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.config = BotConfig()
        self.config.trading.timeframe = "1d"
        self.config.strategy.strategy_name = "breakout_atr"
        self.config.risk.portfolio_max_open_positions = 2
        self.config.risk.cooldown_bars = 3
        self.market_data = {
            "BTCUSDT": generate_synthetic_ohlcv(num_bars=500, freq="1d", seed=10),
            "ETHUSDT": generate_synthetic_ohlcv(num_bars=500, freq="1d", seed=20),
            "SOLUSDT": generate_synthetic_ohlcv(num_bars=500, freq="1d", seed=30),
        }

    def test_portfolio_backtest_runs_and_returns_per_symbol_summary(self) -> None:
        engine = PortfolioBacktestEngine(self.config, strategy_name="breakout_atr")
        res = engine.run(self.market_data)
        self.assertEqual(res.metrics["initial_balance"], 10000.0)
        self.assertEqual(res.metrics["symbols_count"], 3)
        self.assertEqual(len(res.per_symbol_summary), 3)
        self.assertGreater(len(res.equity_curve), 0)

    def test_bnb_fee_discount_reduces_effective_commission(self) -> None:
        cfg_std = BotConfig()
        cfg_std.trading.commission_rate = 0.001
        cfg_std.trading.use_bnb_fee_discount = False

        cfg_bnb = BotConfig()
        cfg_bnb.trading.commission_rate = 0.001
        cfg_bnb.trading.use_bnb_fee_discount = True

        self.assertAlmostEqual(cfg_std.trading.effective_commission_rate, 0.001, places=6)
        self.assertAlmostEqual(cfg_bnb.trading.effective_commission_rate, 0.00075, places=6)


if __name__ == "__main__":
    unittest.main()
