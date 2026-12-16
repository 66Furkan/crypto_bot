"""Binance geçmiş ve gerçek zamanlı OHLCV veri alma modülü (REST + WebSocket)."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import requests

try:
    import websocket  # type: ignore
except ImportError:
    websocket = None

logger = logging.getLogger("crypto_bot.data")

BINANCE_REST_URL = "https://api.binance.com"
BINANCE_TESTNET_REST_URL = "https://testnet.binance.vision"
BINANCE_WS_URL = "wss://stream.binance.com:9443/ws"

TIMEFRAME_TO_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


class BinanceDataClient:
    """Binance public REST API üzerinden geçmiş ve anlık piyasa verilerini çeker."""

    def __init__(
        self,
        testnet: bool = False,
        cache_dir: Optional[Path] = None,
        max_retries: int = 5,
        retry_backoff_sec: float = 1.5,
        timeout_sec: int = 15,
    ) -> None:
        self.base_url = BINANCE_TESTNET_REST_URL if testnet else BINANCE_REST_URL
        self.cache_dir = cache_dir
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "crypto-bot/1.0"})

    def _request_with_retry(self, endpoint: str, params: dict) -> list | dict:
        """Rate limit (429/418) ve bağlantı kopmalarını exponential backoff ile yönetir."""
        url = f"{self.base_url}{endpoint}"
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout_sec)
                if response.status_code in (429, 418):
                    retry_after = float(response.headers.get("Retry-After", self.retry_backoff_sec * attempt))
                    logger.warning(
                        "Binance rate limit (%s). %.1f sn bekleniyor (deneme %d/%d).",
                        response.status_code,
                        retry_after,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(retry_after)
                    continue

                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                wait_sec = self.retry_backoff_sec * (2 ** (attempt - 1))
                logger.warning(
                    "Binance API bağlantı hatası: %s. %.1f sn sonra tekrar deneniyor (%d/%d).",
                    exc,
                    wait_sec,
                    attempt,
                    self.max_retries,
                )
                if attempt == self.max_retries:
                    raise RuntimeError(f"Binance veri isteği {self.max_retries} denemede başarısız oldu: {exc}") from exc
                time.sleep(wait_sec)

        raise RuntimeError("Binance API isteği beklenmeyen şekilde sonlandı.")

    @staticmethod
    def _klines_to_dataframe(raw_klines: list) -> pd.DataFrame:
        """Ham Binance kline listesini temiz OHLCV DataFrame'e dönüştürür."""
        if not raw_klines:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "close_time"])

        cols = [
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "num_trades",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ]
        df = pd.DataFrame(raw_klines, columns=cols)
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)

        df = df[["timestamp", "open", "high", "low", "close", "volume", "close_time"]]
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        return df

    def fetch_historical_klines(
        self,
        symbol: str,
        interval: str = "1h",
        start_str: Optional[str] = None,
        end_str: Optional[str] = None,
        limit_total: int = 2000,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Sayfalama yaparak geçmiş OHLCV mum verilerini çeker.

        Not: Yalnızca kapanmış mumları döndürür (devam eden son mum hariç tutulur).
        """
        if interval not in TIMEFRAME_TO_MS:
            raise ValueError(f"Desteklenmeyen timeframe: {interval}. Geçerli: {list(TIMEFRAME_TO_MS.keys())}")

        cache_file = None
        if use_cache and self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            safe_start = (start_str or "auto").replace(":", "-")
            safe_end = (end_str or "now").replace(":", "-")
            cache_file = self.cache_dir / f"{symbol}_{interval}_{safe_start}_{safe_end}_{limit_total}.csv"
            if cache_file.exists():
                logger.info("Önbellekten veri yükleniyor: %s", cache_file.name)
                cached = pd.read_csv(cache_file, parse_dates=["timestamp", "close_time"])
                return cached

        step_ms = TIMEFRAME_TO_MS[interval]
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

        end_ms = (
            int(pd.Timestamp(end_str, tz="UTC").timestamp() * 1000)
            if end_str
            else now_ms
        )
        start_ms = (
            int(pd.Timestamp(start_str, tz="UTC").timestamp() * 1000)
            if start_str
            else end_ms - (limit_total * step_ms)
        )

        all_rows: list = []
        cursor = start_ms
        while cursor < end_ms and len(all_rows) < limit_total:
            batch_limit = min(1000, limit_total - len(all_rows))
            params = {
                "symbol": symbol.upper(),
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": batch_limit,
            }
            batch = self._request_with_retry("/api/v3/klines", params=params)
            if not batch:
                break
            all_rows.extend(batch)
            last_open_time = int(batch[-1][0])
            if last_open_time <= cursor:
                break
            cursor = last_open_time + step_ms
            time.sleep(0.15)  # Rate-limit dostu bekleme

        df = self._klines_to_dataframe(all_rows)

        # Look-ahead bias önlemi: Henüz kapanmamış aktif mumu çıkar
        if not df.empty:
            now_utc = pd.Timestamp.now(tz="UTC")
            df = df[df["close_time"] <= now_utc].reset_index(drop=True)

        if cache_file is not None and not df.empty:
            df.to_csv(cache_file, index=False)
            logger.info("Veri önbelleğe kaydedildi: %s (%d mum)", cache_file.name, len(df))

        return df

    def fetch_latest_price(self, symbol: str) -> float:
        """Sembolün güncel spot fiyatını döndürür."""
        data = self._request_with_retry("/api/v3/ticker/price", params={"symbol": symbol.upper()})
        return float(data["price"])


class BinanceKlineStream:
    """Binance WebSocket üzerinden gerçek zamanlı kapanmış mum akışı sağlar.

    WebSocket bağlantısı koparsa otomatik yeniden bağlanır. `websocket-client`
    yüklü değilse REST polling moduna geçer.
    """

    def __init__(
        self,
        symbol: str,
        interval: str,
        on_closed_bar: Callable[[dict], None],
        rest_client: Optional[BinanceDataClient] = None,
        reconnect_delay_sec: float = 5.0,
    ) -> None:
        self.symbol = symbol.lower()
        self.interval = interval
        self.on_closed_bar = on_closed_bar
        self.rest_client = rest_client or BinanceDataClient()
        self.reconnect_delay_sec = reconnect_delay_sec
        self._stop_event = threading.Event()
        self._ws_app = None

    def start(self) -> None:
        """Akışı başlatır (engelleme/blocking modda; Ctrl+C ile durdurulur)."""
        if websocket is None:
            logger.warning("websocket-client kurulu değil; REST polling fallback kullanılıyor.")
            self._run_rest_polling()
            return

        stream_url = f"{BINANCE_WS_URL}/{self.symbol}@kline_{self.interval}"
        logger.info("Binance WebSocket akışı başlatılıyor: %s", stream_url)

        while not self._stop_event.is_set():
            try:
                self._ws_app = websocket.WebSocketApp(
                    stream_url,
                    on_message=self._handle_message,
                    on_error=self._handle_error,
                    on_close=self._handle_close,
                )
                self._ws_app.run_forever(ping_interval=20, ping_timeout=10)
            except Exception as exc:
                logger.error("WebSocket döngü hatası: %s", exc)

            if not self._stop_event.is_set():
                logger.info("%.1f saniye sonra WebSocket yeniden bağlanacak...", self.reconnect_delay_sec)
                self._stop_event.wait(self.reconnect_delay_sec)

    def stop(self) -> None:
        """Akışı güvenli şekilde durdurur."""
        self._stop_event.set()
        if self._ws_app is not None:
            try:
                self._ws_app.close()
            except Exception:
                pass

    def _handle_message(self, _ws, message: str) -> None:
        payload = json.loads(message)
        kline = payload.get("k")
        if not kline:
            return

        # Yalnızca kapanmış mumları stratejiye ilet (Look-ahead koruması)
        if kline.get("x") is True:
            bar = {
                "timestamp": pd.to_datetime(int(kline["t"]), unit="ms", utc=True),
                "close_time": pd.to_datetime(int(kline["T"]), unit="ms", utc=True),
                "open": float(kline["o"]),
                "high": float(kline["h"]),
                "low": float(kline["l"]),
                "close": float(kline["c"]),
                "volume": float(kline["v"]),
            }
            self.on_closed_bar(bar)

    @staticmethod
    def _handle_error(_ws, error) -> None:
        logger.error("WebSocket hatası: %s", error)

    @staticmethod
    def _handle_close(_ws, close_status_code, close_msg) -> None:
        logger.warning("WebSocket bağlantısı kapandı (kod=%s, mesaj=%s).", close_status_code, close_msg)

    def _run_rest_polling(self) -> None:
        """WebSocket yoksa belirli aralıklarla REST üzerinden kapanmış son mumu yoklar."""
        last_seen_ts = None
        poll_sec = max(10.0, min(60.0, TIMEFRAME_TO_MS.get(self.interval, 3_600_000) / 1000 / 12))
        while not self._stop_event.is_set():
            try:
                df = self.rest_client.fetch_historical_klines(
                    symbol=self.symbol.upper(),
                    interval=self.interval,
                    limit_total=3,
                    use_cache=False,
                )
                if not df.empty:
                    latest = df.iloc[-1]
                    if last_seen_ts is None or latest["timestamp"] > last_seen_ts:
                        last_seen_ts = latest["timestamp"]
                        self.on_closed_bar(latest.to_dict())
            except Exception as exc:
                logger.error("REST polling hatası: %s", exc)
            self._stop_event.wait(poll_sec)
