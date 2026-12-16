"""Risk yönetimi kuralları (pozisyon boyutu, trailing stop, breakeven, günlük zarar ve ardışık kayıp) testleri."""

import unittest
from datetime import date

from config.settings import RiskConfig, TradingConfig
from risk.risk_manager import Position, RiskManager


class TestRiskManager(unittest.TestCase):
    def setUp(self) -> None:
        self.risk_cfg = RiskConfig(
            risk_per_trade_pct=0.01,
            stop_loss_pct=0.02,
            take_profit_pct=0.05,
            trailing_stop_pct=0.02,
            use_atr_stops=False,
            breakeven_trigger_atr=0.0,
            max_open_positions=1,
            daily_max_loss_pct=0.04,
            max_consecutive_losses=3,
        )
        self.trading_cfg = TradingConfig(initial_balance=10000.0, position_size_pct=0.25)
        self.rm = RiskManager(self.risk_cfg, self.trading_cfg)

    def test_position_sizing_respects_position_cap(self) -> None:
        qty = self.rm.calculate_position_size(available_cash=10000.0, equity=10000.0, entry_price=50000.0)
        self.assertAlmostEqual(qty, 0.05, places=4)

    def test_consecutive_losses_halt_trading(self) -> None:
        self.rm.on_new_bar(date(2025, 1, 1), 10000.0)
        self.rm.register_trade_result(-50.0)
        self.rm.register_trade_result(-50.0)
        self.assertTrue(self.rm.can_open_position(0, 9900.0).allowed)

        self.rm.register_trade_result(-50.0)
        decision = self.rm.can_open_position(0, 9850.0)
        self.assertFalse(decision.allowed)
        self.assertTrue(self.rm.trading_halted)

    def test_daily_max_loss_halts_and_resets_next_day(self) -> None:
        self.rm.on_new_bar(date(2025, 1, 1), 10000.0)
        self.rm.register_trade_result(-450.0)
        decision = self.rm.can_open_position(0, 9550.0)
        self.assertFalse(decision.allowed)

        self.rm.on_new_bar(date(2025, 1, 2), 9550.0)
        self.assertTrue(self.rm.can_open_position(0, 9550.0).allowed)

    def test_trailing_stop_moves_only_upward(self) -> None:
        pos = Position(
            symbol="BTCUSDT",
            side="LONG",
            entry_time="2025-01-01T00:00:00+00:00",
            entry_price=100.0,
            quantity=1.0,
            entry_fee=0.1,
            stop_loss=98.0,
            take_profit=105.0,
            trailing_stop=98.0,
            highest_price=100.0,
            signal_reason="Test",
        )
        self.rm.update_trailing_stop(pos, 110.0)
        self.assertAlmostEqual(pos.trailing_stop, 107.8, places=4)
        self.rm.update_trailing_stop(pos, 104.0)
        self.assertAlmostEqual(pos.trailing_stop, 107.8, places=4)

    def test_breakeven_arms_after_atr_trigger(self) -> None:
        atr_cfg = RiskConfig(
            use_atr_stops=True,
            atr_stop_multiplier=2.0,
            atr_trailing_multiplier=2.5,
            breakeven_trigger_atr=1.5,
            breakeven_buffer_pct=0.0025,
        )
        rm = RiskManager(atr_cfg, self.trading_cfg)
        pos = Position(
            symbol="BTCUSDT",
            side="LONG",
            entry_time="2025-01-01T00:00:00+00:00",
            entry_price=100.0,
            quantity=1.0,
            entry_fee=0.1,
            stop_loss=96.0,
            take_profit=110.0,
            trailing_stop=95.0,
            highest_price=100.0,
            signal_reason="Test",
        )
        # ATR = 2.0 -> trigger = 100 + 3.0 = 103.0
        rm.update_trailing_stop(pos, 103.5, atr=2.0)
        self.assertTrue(pos.breakeven_armed)
        self.assertAlmostEqual(pos.stop_loss, 100.25, places=4)


if __name__ == "__main__":
    unittest.main()
