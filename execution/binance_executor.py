"""Binance canlı emir yürütme (execution) ve bakiye/pozisyon senkronizasyon modülü.

GÜVENLİK UYARISI:
- Bu modül varsayılan olarak KAPALIDIR (`LIVE_MODE=false`).
- Gerçek emir gönderilebilmesi için `.env` dosyasında hem `LIVE_MODE=true`,
  `PAPER_MODE=false` hem de `LIVE_TRADING_CONFIRM=I_UNDERSTAND_REAL_MONEY_RISK`
  değerlerinin kullanıcı tarafından açıkça ayarlanması gerekir.
- Binance API anahtarı oluşturulurken KESİNLİKLE "Enable Withdrawals" (Para Çekme)
  yetkisi verilmemelidir.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from typing import Any, Optional
from urllib.parse import urlencode

import requests

from config.settings import ExecutionConfig

logger = logging.getLogger("crypto_bot.execution")

BINANCE_LIVE_BASE_URL = "https://api.binance.com"
BINANCE_TESTNET_BASE_URL = "https://testnet.binance.vision"


class LiveTradingDisabledError(PermissionError):
    """LIVE_MODE açıkça yetkilendirilmeden canlı emir çağrıldığında fırlatılır."""


class BinanceLiveExecutor:
    """Binance Spot API ile imzalı Market/Limit emir gönderimi ve hesap senkronizasyonu."""

    def __init__(self, exec_cfg: ExecutionConfig) -> None:
        self.cfg = exec_cfg
        self.base_url = BINANCE_TESTNET_BASE_URL if exec_cfg.binance_testnet else BINANCE_LIVE_BASE_URL
        self.session = requests.Session()
        if exec_cfg.api_key:
            self.session.headers.update({"X-MBX-APIKEY": exec_cfg.api_key})

    def _assert_live_authorized(self) -> None:
        if not self.cfg.is_live_authorized:
            raise LiveTradingDisabledError(
                "Canlı işlem (LIVE_MODE) kapalı veya çift onay eksik! "
                "Gerçek emir göndermek için .env dosyasında PAPER_MODE=false, "
                "LIVE_MODE=true, LIVE_TRADING_CONFIRM=I_UNDERSTAND_REAL_MONEY_RISK "
                "ve geçerli BINANCE_API_KEY / BINANCE_API_SECRET tanımlanmalıdır."
            )

    def _sign_params(self, params: dict[str, Any]) -> str:
        params = dict(params)
        params["timestamp"] = int(time.time() * 1000)
        params.setdefault("recvWindow", 5000)
        query_string = urlencode(params)
        signature = hmac.new(
            self.cfg.api_secret.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{query_string}&signature={signature}"

    def _signed_request(self, method: str, endpoint: str, params: Optional[dict] = None) -> dict:
        self._assert_live_authorized()
        signed_query = self._sign_params(params or {})
        url = f"{self.base_url}{endpoint}?{signed_query}"

        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                resp = self.session.request(method, url, timeout=self.cfg.request_timeout_sec)
                if resp.status_code in (429, 418):
                    retry_after = float(resp.headers.get("Retry-After", self.cfg.retry_backoff_sec * attempt))
                    logger.warning("Binance rate limit (%s). %.1f sn bekleniyor...", resp.status_code, retry_after)
                    time.sleep(retry_after)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                wait_sec = self.cfg.retry_backoff_sec * (2 ** (attempt - 1))
                logger.error("Binance imzalı istek hatası (%d/%d): %s", attempt, self.cfg.max_retries, exc)
                if attempt == self.cfg.max_retries:
                    raise RuntimeError(f"Binance canlı API isteği başarısız: {exc}") from exc
                time.sleep(wait_sec)

        raise RuntimeError("Binance canlı API isteği tamamlanamadı.")

    def verify_account_and_permissions(self) -> dict:
        account = self._signed_request("GET", "/api/v3/account")
        if account.get("canWithdraw") is True and not self.cfg.binance_testnet:
            logger.critical(
                "GÜVENLİK UYARISI: API hesabında para çekme (canWithdraw) aktif görünüyor. "
                "Lütfen Binance API yönetim panelinden para çekme iznini kapatın!"
            )
        return {
            "canTrade": account.get("canTrade", False),
            "canWithdraw": account.get("canWithdraw", False),
            "accountType": account.get("accountType", "UNKNOWN"),
        }

    def sync_positions_and_balance(self, quote_asset: str = "USDT", base_asset: str = "BTC") -> dict:
        account = self._signed_request("GET", "/api/v3/account")
        balances = {
            b["asset"]: {"free": float(b["free"]), "locked": float(b["locked"])}
            for b in account.get("balances", [])
            if float(b["free"]) > 0 or float(b["locked"]) > 0
        }
        open_orders = self._signed_request("GET", "/api/v3/openOrders", {"symbol": f"{base_asset}{quote_asset}"})
        return {
            "quote_balance": balances.get(quote_asset, {"free": 0.0, "locked": 0.0}),
            "base_balance": balances.get(base_asset, {"free": 0.0, "locked": 0.0}),
            "open_orders": open_orders,
        }

    def place_market_order(self, symbol: str, side: str, quantity: float) -> dict:
        """Spot piyasa emri gönderir ve emir durumunu doğrular."""
        side = side.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError("Emir yönü BUY veya SELL olmalıdır.")
        if quantity <= 0:
            raise ValueError("Emir miktarı pozitif olmalıdır.")

        order = self._signed_request(
            "POST",
            "/api/v3/order",
            {
                "symbol": symbol.upper(),
                "side": side,
                "type": "MARKET",
                "quantity": f"{quantity:.6f}",
            },
        )
        logger.info("Canlı MARKET emri gönderildi: %s %s %s -> durum=%s", symbol, side, quantity, order.get("status"))
        if order.get("status") not in {"FILLED", "CANCELED", "REJECTED", "EXPIRED"}:
            order = self.check_order_status(symbol, int(order["orderId"]))
        return order

    def place_limit_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        time_in_force: str = "GTC",
    ) -> dict:
        """Slippage'ı ve komisyonu düşürmek için Spot LIMIT emri gönderir."""
        side = side.upper()
        if side not in {"BUY", "SELL"}:
            raise ValueError("Emir yönü BUY veya SELL olmalıdır.")
        if quantity <= 0 or price <= 0:
            raise ValueError("Emir miktarı ve fiyatı pozitif olmalıdır.")

        order = self._signed_request(
            "POST",
            "/api/v3/order",
            {
                "symbol": symbol.upper(),
                "side": side,
                "type": "LIMIT",
                "timeInForce": time_in_force,
                "quantity": f"{quantity:.6f}",
                "price": f"{price:.4f}",
            },
        )
        logger.info("Canlı LIMIT emri gönderildi: %s %s %s @ %.4f", symbol, side, quantity, price)
        return order

    def check_order_status(self, symbol: str, order_id: int) -> dict:
        return self._signed_request(
            "GET",
            "/api/v3/order",
            {"symbol": symbol.upper(), "orderId": order_id},
        )
