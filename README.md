# Modüler Python Kripto Trading Botu (`crypto_bot`)

Binance spot piyasası için look-ahead bias korumalı, walk-forward doğrulamalı, risk kontrollü ve varsayılan olarak **sadece sanal işlem (Paper Trading)** modunda çalışan modüler otomatik trading sistemi.

## Güvenlik Kuralı

- Varsayılan yapılandırma: `PAPER_MODE=true` ve `LIVE_MODE=false`.
- Gerçek Binance emirleri yalnızca `.env` dosyasında **üç koşulun tamamı** sağlandığında etkinleşir:
  1. `PAPER_MODE=false`
  2. `LIVE_MODE=true`
  3. `LIVE_TRADING_CONFIRM=I_UNDERSTAND_REAL_MONEY_RISK`
- Binance API anahtarınızı oluştururken **kesinlikle `Enable Withdrawals` (Para Çekme) yetkisini vermeyin**. Yalnızca `Enable Reading` ve canlı aşamada `Enable Spot & Margin Trading` yetkilerini (mümkünse IP kısıtlamasıyla) kullanın.

## VS Code Terminal Kurulumu

```bash
cd crypto_bot

# 1. Sanal ortam oluştur ve etkinleştir
# Windows (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux:
# python3 -m venv .venv
# source .venv/bin/activate

# 2. Bağımlılıkları kur
pip install -r requirements.txt

# 3. Unit testleri çalıştır
pytest -v
# (veya: python -m unittest discover -s tests -v)
```

## Çalıştırma Komutları

```bash
# Çevrimdışı sentetik veri ile hızlı backtest + grafik raporu
python main.py --mode backtest --source synthetic --bars 1500

# Gerçek Binance geçmiş verisi ile backtest (API anahtarı gerekmez)
python main.py --mode backtest --source binance --symbol BTCUSDT --timeframe 1h --bars 2000

# Overfitting kontrolü için Walk-Forward doğrulaması
python main.py --mode walk-forward --source binance --symbol BTCUSDT --timeframe 1h --bars 2000 --splits 3

# Gerçek zamanlı Binance WebSocket ile Paper Trading (sanal bakiye)
python main.py --mode paper --source binance --symbol BTCUSDT --timeframe 1h

# Canlı mod güvenlik kilidi ve API izin kontrolü (emir göndermez)
python main.py --mode live-check
```

## Klasör Yapısı

- `config/`: `.env` tabanlı merkezi ayarlar (`settings.py`) ve dönen dosya loglaması (`logging_config.py`).
- `data/`: Binance REST/WebSocket veri istemcisi (`binance_client.py`) ve sentetik test verisi (`synthetic_data.py`).
- `indicators/`: Causal (look-ahead bias içermeyen) EMA 20/50/200, RSI, MACD, Bollinger Bands ve Volume göstergeleri.
- `strategy/`: Kombinasyon tabanlı çok faktörlü sinyal motoru (`multi_factor_strategy.py`).
- `risk/`: Pozisyon boyutlandırma, stop-loss, take-profit, trailing stop, günlük zarar limiti ve ardışık kayıp devre kesicisi.
- `backtest/`: Bar-by-bar backtest motoru (`engine.py`) ve Train/Test + Walk-Forward doğrulaması (`walk_forward.py`).
- `paper_trading/`: Canlı akışta sanal işlem motoru (`engine.py`) ve atomik JSON durum kaydı (`state_store.py`).
- `execution/`: Çift güvenlik kilitli Binance canlı emir ve bakiye/pozisyon senkronizasyon modülü (`binance_executor.py`).
- `reports/`: CSV/JSON işlem günlüğü ve 4 panelli Matplotlib + opsiyonel Plotly grafik üreticisi.
- `tests/`: Gösterge, strateji, risk, backtest, durum kalıcılığı ve canlı güvenlik kilidi unit testleri.
