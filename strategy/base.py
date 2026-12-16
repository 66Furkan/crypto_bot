"""Strateji soyut temel sınıfı ve sinyal sabitleri."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

import pandas as pd


class SignalType(str, Enum):
    HOLD = "HOLD"
    BUY = "BUY"
    SELL = "SELL"


class BaseStrategy(ABC):
    """Tüm trading stratejilerinin türetileceği temel arayüz."""

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Gösterge eklenmiş DataFrame'e `signal` ve `signal_reason` kolonlarını ekler."""
        raise NotImplementedError
