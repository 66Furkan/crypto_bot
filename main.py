"""Modüler Binance Kripto Trading Botu - Ana Giriş Noktası (CLI).

Varsayılan çalışma modu güvenlidir: PAPER_MODE=true, LIVE_MODE=false.
"""

from __future__ import annotations

import argparse
import json
import sys

from backtest.engine import BacktestEngine
from backtest.portfolio_engine import PortfolioBacktestEngine
from backtest.walk_forward import run_walk_forward_validation, train_test_split_backtest
from config.logging_config import setup_logging
from config.settings import BotConfig, load_config
from data.binance_client import BinanceDataClient
from data.synthetic_data import generate_synthetic_ohlcv
from execution.binance_executor import BinanceLiveExecutor, LiveTradingDisabledError
from paper_trading.engine import PaperTradingEngine
from paper_trading.portfolio_engine import PortfolioPaperEngine
from reports.reporter import PerformanceReporter
from strategy.factory import AVAILABLE_STRATEGIES, create_strategy


def _load_market_data(config: BotConfig, source: str, bars: int, start: str | None, end: str | None, symbol: str | None = None, seed: int = 42):
    target_symbol = (symbol or config.trading.symbol).upper()
    if source == "synthetic":
        return generate_synthetic_ohlcv(num_bars=bars, freq=config.trading.timeframe, seed=seed)

    client = BinanceDataClient(
        testnet=False,
        cache_dir=config.data_cache_dir,
        max_retries=config.execution.max_retries,
        retry_backoff_sec=config.execution.retry_backoff_sec,
    )
    return client.fetch_historical_klines(
        symbol=target_symbol,
        interval=config.trading.timeframe,
        start_str=start,
        end_str=end,
        limit_total=bars,
        use_cache=True,
    )


def _print_metrics(title: str, metrics: dict) -> None:
    print(f"\n{'=' * 64}")
    print(f" {title}")
    print(f"{'=' * 64}")
    for key, value in metrics.items():
        print(f"  {key:<26}: {value}")
    print(f"{'=' * 64}\n")


def run_backtest_cli(config: BotConfig, args: argparse.Namespace) -> None:
    df = _load_market_data(config, args.source, args.bars, args.start, args.end)
    strat_name = config.strategy.strategy_name
    strategy = create_strategy(strat_name, config.indicators, config.strategy)

    engine = BacktestEngine(config, strategy)
    result = engine.run(df)
    _print_metrics(
        f"BACKTEST [{strat_name}] ({config.trading.symbol} | {config.trading.timeframe} | {len(df)} mum)",
        result.metrics,
    )

    train_res, test_res = train_test_split_backtest(df, config, train_ratio=0.70, strategy_name=strat_name)
    print(
        f"Train (%70) ROI: {train_res.metrics['roi_pct']:+.2f}% (İşlem: {train_res.metrics['total_trades']}) | "
        f"Test (%30) ROI: {test_res.metrics['roi_pct']:+.2f}% (İşlem: {test_res.metrics['total_trades']})"
    )

    reporter = PerformanceReporter(config.reports_output_dir)
    prefix = f"{config.trading.symbol}_{config.trading.timeframe}_{strat_name}"
    outputs = reporter.generate_backtest_report(result, prefix=prefix)
    print("Rapor dosyaları kaydedildi:")
    for label, path in outputs.items():
        print(f"  - {label}: {path}")


def run_portfolio_cli(config: BotConfig, args: argparse.Namespace) -> None:
    """Çoklu coin portföy backtesti (ortak sermaye, cooldown, komisyon optimizasyonu)."""
    symbols = config.trading.portfolio_symbols
    strat_name = config.strategy.strategy_name

    market_data = {}
    for idx, sym in enumerate(symbols):
        df = _load_market_data(config, args.source, args.bars, args.start, args.end, symbol=sym, seed=42 + idx * 7)
        if not df.empty:
            market_data[sym] = df

    engine = PortfolioBacktestEngine(config, strategy_name=strat_name)
    result = engine.run(market_data)

    _print_metrics(
        f"ÇOKLU COİN PORTFÖY [{strat_name}] ({len(market_data)} coin | {config.trading.timeframe} | "
        f"MaxPoz={config.risk.portfolio_max_open_positions} | Cooldown={config.risk.cooldown_bars})",
        result.metrics,
    )

    # Kronolojik Train (%70) / Test (%30) ayrımı
    train_data = {s: d.iloc[: int(len(d) * 0.70)].reset_index(drop=True) for s, d in market_data.items()}
    test_data = {s: d.iloc[int(len(d) * 0.70) :].reset_index(drop=True) for s, d in market_data.items()}
    train_res = engine.run(train_data)
    test_res = engine.run(test_data)
    print(
        f"Portföy Train (%70) ROI: {train_res.metrics['roi_pct']:+.2f}% (İşlem: {train_res.metrics['total_trades']}) | "
        f"Test (%30) ROI: {test_res.metrics['roi_pct']:+.2f}% (İşlem: {test_res.metrics['total_trades']})\n"
    )

    print(f"{'Sembol':<10} | {'İşlem':>6} | {'Win %':>7} | {'Net P/L (USDT)':>15} | {'Komisyon (USDT)':>15}")
    print("-" * 64)
    for row in result.per_symbol_summary:
        print(
            f"{row['symbol']:<10} | {row['trades']:>6} | {row['win_rate_pct']:>6.1f}% | "
            f"{row['net_pnl']:>+15.2f} | {row['total_fees']:>15.2f}"
        )

    reporter = PerformanceReporter(config.reports_output_dir)
    csv_path = reporter.save_trades_csv(result.trades, f"portfolio_{config.trading.timeframe}_{strat_name}_trades.csv")
    json_path = reporter.save_metrics_json(result.metrics, f"portfolio_{config.trading.timeframe}_{strat_name}_metrics.json")
    print(f"\nPortföy raporları kaydedildi:\n  - {csv_path}\n  - {json_path}")


def run_compare_cli(config: BotConfig, args: argparse.Namespace) -> None:
    df = _load_market_data(config, args.source, args.bars, args.start, args.end)
    print(f"\n{'=' * 102}")
    print(f" STRATEJİ KIYASLAMA ({config.trading.symbol} | {config.trading.timeframe} | {len(df)} mum | ATR Stop={config.risk.use_atr_stops})")
    print(f"{'=' * 102}")
    header = (
        f"{'Strateji':<15} | {'ROI %':>7} | {'Train%':>7} | {'Test%':>7} | "
        f"{'İşlem':>5} | {'Win%':>6} | {'PF':>6} | {'MaxDD%':>6} | {'Sharpe':>7} | {'Ücret':>7}"
    )
    print(header)
    print("-" * 102)

    best_name = None
    best_result = None
    best_sharpe = -float("inf")

    for strat_name in AVAILABLE_STRATEGIES:
        strategy = create_strategy(strat_name, config.indicators, config.strategy)
        res = BacktestEngine(config, strategy).run(df)
        train_res, test_res = train_test_split_backtest(df, config, train_ratio=0.70, strategy_name=strat_name)
        m = res.metrics
        pf_str = f"{m['profit_factor']:.2f}" if isinstance(m["profit_factor"], (int, float)) else str(m["profit_factor"])
        print(
            f"{strat_name:<15} | {m['roi_pct']:>+6.2f}% | {train_res.metrics['roi_pct']:>+6.2f}% | "
            f"{test_res.metrics['roi_pct']:>+6.2f}% | {m['total_trades']:>5} | {m['win_rate_pct']:>5.1f}% | "
            f"{pf_str:>6} | {m['max_drawdown_pct']:>5.2f}% | {m['sharpe_ratio']:>7.3f} | {m['total_fees']:>7.2f}"
        )
        if m["sharpe_ratio"] > best_sharpe:
            best_sharpe = m["sharpe_ratio"]
            best_name = strat_name
            best_result = res

    print(f"{'=' * 102}")
    if best_name and best_result:
        reporter = PerformanceReporter(config.reports_output_dir)
        prefix = f"{config.trading.symbol}_{config.trading.timeframe}_best_{best_name}"
        outputs = reporter.generate_backtest_report(best_result, prefix=prefix)
        print(f"En yüksek Sharpe oranına sahip strateji: {best_name} (Rapor kaydedildi: {outputs['chart_png'].name})\n")


def run_walk_forward_cli(config: BotConfig, args: argparse.Namespace) -> None:
    df = _load_market_data(config, args.source, args.bars, args.start, args.end)
    strat_name = config.strategy.strategy_name
    wf_results = run_walk_forward_validation(df, config, n_splits=args.splits, strategy_name=strat_name)
    print(f"\n{'=' * 72}")
    print(f" WALK-FORWARD [{strat_name}] ({config.trading.symbol} | {len(wf_results)} pencere)")
    print(f"{'=' * 72}")
    for w in wf_results:
        print(
            f"Pencere #{w.window_index} | Train ROI: {w.train_roi_pct:+.2f}% | "
            f"Test ROI: {w.test_roi_pct:+.2f}% | Test Sharpe: {w.test_sharpe:.3f} | "
            f"MaxDD: {w.test_max_drawdown_pct:.2f}% | İşlem: {w.test_trades} | "
            f"Parametreler: {w.best_params}"
        )


def run_paper_cli(config: BotConfig, args: argparse.Namespace) -> None:
    if config.execution.live_mode:
        print("UYARI: Paper modunda çalışılırken gerçek Binance emri GÖNDERİLMEZ.")

    strategy = create_strategy(config.strategy.strategy_name, config.indicators, config.strategy)
    engine = PaperTradingEngine(config, strategy)

    if args.source == "synthetic":
        df = generate_synthetic_ohlcv(num_bars=max(320, args.bars), freq=config.trading.timeframe)
        engine.bootstrap_history(initial_df=df.iloc[:250])
        for idx in range(250, len(df)):
            engine.on_closed_bar(df.iloc[idx].to_dict())
        print(
            f"Çevrimdışı Paper Simülasyonu tamamlandı | Nakit: {engine.cash:.2f} USDT | "
            f"Tamamlanan işlem: {len(engine.trades)} | Açık pozisyon: {'VAR' if engine.position else 'YOK'}"
        )
        reporter = PerformanceReporter(config.reports_output_dir)
        csv_path = reporter.save_trades_csv(engine.trades, "paper_trades.csv")
        print(f"Paper işlem günlüğü: {csv_path}")
    else:
        engine.run_live_stream()


def run_paper_portfolio_cli(config: BotConfig) -> None:
    engine = PortfolioPaperEngine(config, strategy_name=config.strategy.strategy_name)
    engine.run_forever()


def run_live_check_cli(config: BotConfig) -> None:
    executor = BinanceLiveExecutor(config.execution)
    try:
        perms = executor.verify_account_and_permissions()
        print("Binance hesap doğrulaması başarılı:")
        print(json.dumps(perms, indent=2, ensure_ascii=False))
    except LiveTradingDisabledError as exc:
        print(f"[GÜVENLİK KİLİDİ AKTİF] {exc}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modüler Binance Kripto Trading Botu")
    parser.add_argument(
        "--mode",
        choices=["backtest", "portfolio", "compare", "walk-forward", "paper", "paper-portfolio", "live-check"],
        default="portfolio",
        help="Çalışma modu (varsayılan: portfolio)",
    )
    parser.add_argument(
        "--strategy",
        choices=list(AVAILABLE_STRATEGIES),
        default=None,
        help="Strateji seçimi: multi_factor | pullback_atr | breakout_atr | mtf_precision",
    )
    parser.add_argument(
        "--source",
        choices=["binance", "synthetic"],
        default="binance",
        help="Veri kaynağı: binance veya synthetic",
    )
    parser.add_argument("--symbol", type=str, default=None, help="Tekil sembol (örn: BTCUSDT)")
    parser.add_argument("--symbols", type=str, default=None, help="Portföy sembolleri (virgülle: BTCUSDT,ETHUSDT,...)")
    parser.add_argument("--timeframe", type=str, default=None, help="Örn: 1h, 4h, 1d")
    parser.add_argument("--bars", type=int, default=1800, help="Çekilecek/üretilecek mum sayısı")
    parser.add_argument("--start", type=str, default=None, help="Başlangıç tarihi (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="Bitiş tarihi (YYYY-MM-DD)")
    parser.add_argument("--splits", type=int, default=3, help="Walk-forward pencere sayısı")
    parser.add_argument("--bnb-discount", action="store_true", help="%25 BNB komisyon indirimini simüle et (%0.075)")
    parser.add_argument("--limit-orders", action="store_true", help="Limit emir (düşük slippage) modunu simüle et")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config()
    if args.symbol:
        config.trading.symbol = args.symbol.upper()
    if args.symbols:
        config.trading.portfolio_symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.timeframe:
        config.trading.timeframe = args.timeframe
    if args.strategy:
        config.strategy.strategy_name = args.strategy
    if args.bnb_discount:
        config.trading.use_bnb_fee_discount = True
    if args.limit_orders:
        config.trading.prefer_limit_orders = True

    logger = setup_logging(config.logs_dir, level=config.log_level)
    logger.info(
        "Bot başlatıldı | Mod=%s | Strateji=%s | Timeframe=%s | Komisyon=%.4f%% | PAPER_MODE=%s | LIVE_MODE=%s",
        args.mode,
        config.strategy.strategy_name,
        config.trading.timeframe,
        config.trading.effective_commission_rate * 100.0,
        config.execution.paper_mode,
        config.execution.live_mode,
    )

    if args.mode == "backtest":
        run_backtest_cli(config, args)
    elif args.mode == "portfolio":
        run_portfolio_cli(config, args)
    elif args.mode == "compare":
        run_compare_cli(config, args)
    elif args.mode == "walk-forward":
        run_walk_forward_cli(config, args)
    elif args.mode == "paper":
        run_paper_cli(config, args)
    elif args.mode == "paper-portfolio":
        run_paper_portfolio_cli(config)
    elif args.mode == "live-check":
        run_live_check_cli(config)

    return 0


if __name__ == "__main__":
    sys.exit(main())
