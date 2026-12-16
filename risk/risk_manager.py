"""Risk yönetimi, pozisyon boyutlandırma, sabit/ATR stop-loss, Breakeven, trailing stop ve devre kesiciler."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
from typing import Optional

from config.settings import RiskConfig, TradingConfig


@dataclass
class Position:
    """Açık bir pozisyonun anlık durumu."""

    symbol: str
    side: str
    entry_time: str
    entry_price: float
    quantity: float
    entry_fee: float
    stop_loss: float
    take_profit: float
    trailing_stop: Optional[float]
    highest_price: float
    signal_reason: str
    breakeven_armed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Position":
        data = dict(data)
        data.setdefault("breakeven_armed", False)
        return cls(**data)


@dataclass
class TradeRecord:
    """Kapanmış bir işlemin raporlama kaydı."""

    timestamp: str
    exit_time: str
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    fee: float
    pnl: float
    pnl_pct: float
    stop_loss: float
    take_profit: float
    signal_reason: str
    exit_reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RiskDecision:
    """Yeni bir işleme giriş izni ve nedenini taşır."""

    allowed: bool
    reason: str


class RiskManager:
    """Pozisyon büyüklüğü, günlük zarar limiti, ardışık kayıp, Breakeven ve trailing stop yöneticisi."""

    def __init__(self, risk_cfg: RiskConfig, trading_cfg: TradingConfig) -> None:
        self.risk_cfg = risk_cfg
        self.trading_cfg = trading_cfg
        self.current_day: Optional[date] = None
        self.daily_start_equity: float = trading_cfg.initial_balance
        self.daily_realized_pnl: float = 0.0
        self.consecutive_losses: int = 0
        self.trading_halted: bool = False
        self.halt_reason: str = ""

    def reset_state(self, initial_equity: float) -> None:
        self.current_day = None
        self.daily_start_equity = initial_equity
        self.daily_realized_pnl = 0.0
        self.consecutive_losses = 0
        self.trading_halted = False
        self.halt_reason = ""

    def on_new_bar(self, bar_date: date, current_equity: float) -> None:
        if self.current_day != bar_date:
            self.current_day = bar_date
            self.daily_start_equity = current_equity
            self.daily_realized_pnl = 0.0
            if self.trading_halted and "Günlük maksimum zarar" in self.halt_reason:
                self.trading_halted = False
                self.halt_reason = ""

    def can_open_position(self, open_positions_count: int, current_equity: float) -> RiskDecision:
        if self.trading_halted:
            return RiskDecision(False, f"İşlem durduruldu: {self.halt_reason}")

        if open_positions_count >= self.risk_cfg.max_open_positions:
            return RiskDecision(
                False,
                f"Maksimum açık pozisyon limitine ulaşıldı ({self.risk_cfg.max_open_positions}).",
            )

        if self.consecutive_losses >= self.risk_cfg.max_consecutive_losses:
            self.trading_halted = True
            self.halt_reason = f"Arka arkaya {self.consecutive_losses} kayıp limitine ulaşıldı."
            return RiskDecision(False, self.halt_reason)

        if self.daily_start_equity > 0:
            daily_loss_ratio = -self.daily_realized_pnl / self.daily_start_equity
            if daily_loss_ratio >= self.risk_cfg.daily_max_loss_pct:
                self.trading_halted = True
                self.halt_reason = (
                    f"Günlük maksimum zarar limiti aşıldı ({daily_loss_ratio:.2%} >= "
                    f"{self.risk_cfg.daily_max_loss_pct:.2%})."
                )
                return RiskDecision(False, self.halt_reason)

        if current_equity < self.risk_cfg.min_notional_usdt:
            return RiskDecision(False, "Mevcut bakiye minimum işlem tutarının altında.")

        return RiskDecision(True, "OK")

    def calculate_position_size(
        self,
        available_cash: float,
        equity: float,
        entry_price: float,
        atr: Optional[float] = None,
    ) -> float:
        if entry_price <= 0 or available_cash <= 0 or equity <= 0:
            return 0.0

        if self.risk_cfg.use_atr_stops and atr is not None and atr > 0:
            stop_distance = atr * self.risk_cfg.atr_stop_multiplier
        else:
            stop_distance = entry_price * self.risk_cfg.stop_loss_pct

        if stop_distance > 0:
            risk_amount = equity * self.risk_cfg.risk_per_trade_pct
            qty_by_risk = risk_amount / stop_distance
        else:
            qty_by_risk = float("inf")

        max_notional_by_pct = equity * self.trading_cfg.position_size_pct
        max_affordable_notional = available_cash / (1.0 + self.trading_cfg.commission_rate)
        target_notional = min(qty_by_risk * entry_price, max_notional_by_pct, max_affordable_notional)

        if target_notional < self.risk_cfg.min_notional_usdt:
            return 0.0

        return round(target_notional / entry_price, 6)

    def compute_exit_levels(
        self,
        entry_price: float,
        atr: Optional[float] = None,
    ) -> tuple[float, float, Optional[float]]:
        if self.risk_cfg.use_atr_stops and atr is not None and atr > 0:
            stop_loss = max(0.0, entry_price - (atr * self.risk_cfg.atr_stop_multiplier))
            take_profit = (
                entry_price + (atr * self.risk_cfg.atr_tp_multiplier)
                if self.risk_cfg.atr_tp_multiplier > 0
                else float("inf")
            )
            trailing_stop = (
                max(0.0, entry_price - (atr * self.risk_cfg.atr_trailing_multiplier))
                if self.risk_cfg.atr_trailing_multiplier > 0
                else None
            )
            return stop_loss, take_profit, trailing_stop

        stop_loss = entry_price * (1.0 - self.risk_cfg.stop_loss_pct)
        take_profit = (
            entry_price * (1.0 + self.risk_cfg.take_profit_pct)
            if self.risk_cfg.take_profit_pct > 0
            else float("inf")
        )
        trailing_stop = (
            entry_price * (1.0 - self.risk_cfg.trailing_stop_pct)
            if self.risk_cfg.trailing_stop_pct > 0
            else None
        )
        return stop_loss, take_profit, trailing_stop

    def update_trailing_stop(
        self,
        position: Position,
        bar_high: float,
        atr: Optional[float] = None,
    ) -> None:
        """Fiyat yükseldikçe Breakeven korumasını etkinleştirir ve trailing stop'u yukarı çeker."""
        if bar_high <= position.highest_price:
            return
        position.highest_price = bar_high

        # 1) Breakeven koruması: Fiyat hedef kâr eşiğine ulaşırsa stop-loss maliyete (+komisyon payı) çekilir
        if not position.breakeven_armed and self.risk_cfg.breakeven_trigger_atr > 0:
            trigger_dist = (
                atr * self.risk_cfg.breakeven_trigger_atr
                if (self.risk_cfg.use_atr_stops and atr is not None and atr > 0)
                else position.entry_price * self.risk_cfg.stop_loss_pct
            )
            if bar_high >= position.entry_price + trigger_dist:
                be_level = position.entry_price * (1.0 + self.risk_cfg.breakeven_buffer_pct)
                if be_level > position.stop_loss:
                    position.stop_loss = be_level
                position.breakeven_armed = True

        # 2) Trailing stop güncelleme (yalnızca yukarı)
        if self.risk_cfg.use_atr_stops and atr is not None and atr > 0:
            if self.risk_cfg.atr_trailing_multiplier <= 0:
                return
            candidate = position.highest_price - (atr * self.risk_cfg.atr_trailing_multiplier)
        else:
            if self.risk_cfg.trailing_stop_pct <= 0:
                return
            candidate = position.highest_price * (1.0 - self.risk_cfg.trailing_stop_pct)

        if position.trailing_stop is None or candidate > position.trailing_stop:
            position.trailing_stop = candidate

    def register_trade_result(self, pnl: float) -> None:
        self.daily_realized_pnl += pnl
        if pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= self.risk_cfg.max_consecutive_losses:
                self.trading_halted = True
                self.halt_reason = f"Arka arkaya {self.consecutive_losses} kayıp limitine ulaşıldı."
        else:
            self.consecutive_losses = 0

    def export_state(self) -> dict:
        return {
            "current_day": self.current_day.isoformat() if self.current_day else None,
            "daily_start_equity": self.daily_start_equity,
            "daily_realized_pnl": self.daily_realized_pnl,
            "consecutive_losses": self.consecutive_losses,
            "trading_halted": self.trading_halted,
            "halt_reason": self.halt_reason,
        }

    def import_state(self, state: dict) -> None:
        if not state:
            return
        raw_day = state.get("current_day")
        self.current_day = date.fromisoformat(raw_day) if raw_day else None
        self.daily_start_equity = float(state.get("daily_start_equity", self.trading_cfg.initial_balance))
        self.daily_realized_pnl = float(state.get("daily_realized_pnl", 0.0))
        self.consecutive_losses = int(state.get("consecutive_losses", 0))
        self.trading_halted = bool(state.get("trading_halted", False))
        self.halt_reason = str(state.get("halt_reason", ""))
