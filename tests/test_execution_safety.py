"""LIVE_MODE güvenlik kilidi ve varsayılan paper mode koruması testleri."""

import unittest

from config.settings import ExecutionConfig
from execution.binance_executor import BinanceLiveExecutor, LiveTradingDisabledError


class TestExecutionSafety(unittest.TestCase):
    def test_default_config_blocks_live_orders(self) -> None:
        cfg = ExecutionConfig()
        self.assertTrue(cfg.paper_mode)
        self.assertFalse(cfg.live_mode)
        self.assertFalse(cfg.is_live_authorized)

        executor = BinanceLiveExecutor(cfg)
        with self.assertRaises(LiveTradingDisabledError):
            executor.place_market_order("BTCUSDT", "BUY", 0.001)

    def test_live_mode_without_explicit_confirmation_still_blocked(self) -> None:
        cfg = ExecutionConfig(
            paper_mode=False,
            live_mode=True,
            live_trading_confirm="NO",
            api_key="dummy_key",
            api_secret="dummy_secret",
        )
        self.assertFalse(cfg.is_live_authorized)
        executor = BinanceLiveExecutor(cfg)
        with self.assertRaises(LiveTradingDisabledError):
            executor.verify_account_and_permissions()

    def test_live_mode_authorized_only_with_all_guards(self) -> None:
        cfg = ExecutionConfig(
            paper_mode=False,
            live_mode=True,
            live_trading_confirm="I_UNDERSTAND_REAL_MONEY_RISK",
            api_key="dummy_key",
            api_secret="dummy_secret",
        )
        self.assertTrue(cfg.is_live_authorized)


if __name__ == "__main__":
    unittest.main()
