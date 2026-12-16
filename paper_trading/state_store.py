"""Açık pozisyon ve bakiye durumunu diske atomik kaydeden durum deposu (state persistence)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("crypto_bot.state_store")


class StateStore:
    """Program kapansa dahi açık pozisyonların ve sanal bakiyenin kaybolmamasını sağlar."""

    def __init__(self, state_file: Path) -> None:
        self.state_file = state_file
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {}
        try:
            with self.state_file.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Durum dosyası okunamadı (%s): %s", self.state_file, exc)
            return {}

    def save(self, state: dict[str, Any]) -> None:
        """Önce geçici dosyaya yazıp yeniden adlandırarak yarım yazma (corruption) riskini önler."""
        tmp_file = self.state_file.with_suffix(".tmp")
        with tmp_file.open("w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, ensure_ascii=False)
        tmp_file.replace(self.state_file)
