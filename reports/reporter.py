"""İşlem günlüğü (CSV/JSON) ve performans grafikleri (Matplotlib + opsiyonel Plotly) üreten raporlama modülü."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtest.engine import BacktestResult
from risk.risk_manager import TradeRecord

try:
    import plotly.graph_objects as go  # type: ignore
    from plotly.subplots import make_subplots  # type: ignore
except ImportError:
    go = None
    make_subplots = None

logger = logging.getLogger("crypto_bot.reports")


class PerformanceReporter:
    """Backtest ve Paper Trading sonuçlarını tablo, JSON ve grafiklere dönüştürür."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_trades_csv(self, trades: List[TradeRecord], filename: str = "trades.csv") -> Path:
        path = self.output_dir / filename
        columns = [
            "timestamp", "exit_time", "symbol", "side", "entry_price", "exit_price",
            "quantity", "fee", "pnl", "pnl_pct", "stop_loss", "take_profit",
            "signal_reason", "exit_reason",
        ]
        df = pd.DataFrame([t.to_dict() for t in trades], columns=columns)
        df.to_csv(path, index=False)
        return path

    def save_metrics_json(self, metrics: dict, filename: str = "summary_metrics.json") -> Path:
        path = self.output_dir / filename
        with path.open("w", encoding="utf-8") as fh:
            json.dump(metrics, fh, indent=2, ensure_ascii=False)
        return path

    def generate_backtest_report(self, result: BacktestResult, prefix: str = "backtest") -> dict[str, Path]:
        """CSV, JSON, PNG ve (plotly yüklüyse) interaktif HTML rapor dosyalarını üretir."""
        trades_csv = self.save_trades_csv(result.trades, f"{prefix}_trades.csv")
        metrics_json = self.save_metrics_json(result.metrics, f"{prefix}_metrics.json")
        chart_png = self._plot_matplotlib_dashboard(result, self.output_dir / f"{prefix}_dashboard.png")

        outputs = {
            "trades_csv": trades_csv,
            "metrics_json": metrics_json,
            "chart_png": chart_png,
        }

        if go is not None and make_subplots is not None:
            html_path = self._plot_plotly_dashboard(result, self.output_dir / f"{prefix}_dashboard.html")
            outputs["chart_html"] = html_path

        logger.info("Rapor dosyaları oluşturuldu: %s", {k: str(v.name) for k, v in outputs.items()})
        return outputs

    @staticmethod
    def _plot_matplotlib_dashboard(result: BacktestResult, output_path: Path) -> Path:
        signals_df = result.signals_df
        equity_df = result.equity_curve
        trades = result.trades

        fig, axes = plt.subplots(4, 1, figsize=(14, 15), gridspec_kw={"height_ratios": [2.2, 1.5, 1.1, 1.2]})
        fig.patch.set_facecolor("#ffffff")

        # 1. Fiyat + EMA + Entry/Exit Noktaları
        ax1 = axes[0]
        ax1.plot(signals_df["timestamp"], signals_df["close"], label="Close", color="#1f2937", linewidth=1.2)
        if "ema_fast" in signals_df:
            ax1.plot(signals_df["timestamp"], signals_df["ema_fast"], label="EMA Fast", color="#2563eb", linewidth=0.9, alpha=0.8)
        if "ema_mid" in signals_df:
            ax1.plot(signals_df["timestamp"], signals_df["ema_mid"], label="EMA Mid", color="#d97706", linewidth=0.9, alpha=0.8)
        if "ema_slow" in signals_df:
            ax1.plot(signals_df["timestamp"], signals_df["ema_slow"], label="EMA Slow", color="#7c3aed", linewidth=1.0, alpha=0.7)

        if trades:
            entry_times = [pd.Timestamp(t.timestamp) for t in trades]
            entry_prices = [t.entry_price for t in trades]
            exit_times = [pd.Timestamp(t.exit_time) for t in trades]
            exit_prices = [t.exit_price for t in trades]
            ax1.scatter(entry_times, entry_prices, marker="^", color="#16a34a", s=65, zorder=5, label="Entry (BUY)")
            ax1.scatter(exit_times, exit_prices, marker="v", color="#dc2626", s=65, zorder=5, label="Exit (SELL)")

        ax1.set_title("Fiyat Grafiği ve Alım/Satım (Entry/Exit) Noktaları", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Fiyat (USDT)")
        ax1.legend(loc="upper left", ncol=3, fontsize=8)
        ax1.grid(True, alpha=0.25)

        # 2. Equity Curve
        ax2 = axes[1]
        ax2.plot(equity_df["timestamp"], equity_df["equity"], color="#0f766e", linewidth=1.6, label="Equity (USDT)")
        ax2.axhline(result.metrics["initial_balance"], color="#6b7280", linestyle="--", linewidth=0.9, label="Başlangıç")
        ax2.set_title(
            f"Equity Curve | Net P/L: {result.metrics['net_pnl']:+.2f} USDT (ROI: {result.metrics['roi_pct']:+.2f}%)",
            fontsize=11,
            fontweight="bold",
        )
        ax2.set_ylabel("Bakiye (USDT)")
        ax2.legend(loc="upper left", fontsize=8)
        ax2.grid(True, alpha=0.25)

        # 3. Drawdown
        ax3 = axes[2]
        ax3.fill_between(equity_df["timestamp"], equity_df["drawdown_pct"], 0, color="#ef4444", alpha=0.35)
        ax3.plot(equity_df["timestamp"], equity_df["drawdown_pct"], color="#b91c1c", linewidth=1.0)
        ax3.set_title(f"Drawdown (%) | Maksimum Drawdown: {result.metrics['max_drawdown_pct']:.2f}%", fontsize=11, fontweight="bold")
        ax3.set_ylabel("Drawdown %")
        ax3.grid(True, alpha=0.25)

        # 4. İşlem Sonuçları (Trade P/L)
        ax4 = axes[3]
        if trades:
            pnls = [t.pnl for t in trades]
            colors = ["#16a34a" if p > 0 else "#dc2626" for p in pnls]
            ax4.bar(range(1, len(pnls) + 1), pnls, color=colors, alpha=0.85)
            ax4.axhline(0, color="#374151", linewidth=0.8)
        else:
            ax4.text(0.5, 0.5, "İşlem kaydı bulunmuyor", ha="center", va="center", transform=ax4.transAxes)
        ax4.set_title(
            f"İşlem Sonuçları (P/L) | Toplam: {result.metrics['total_trades']} | Win Rate: {result.metrics['win_rate_pct']:.1f}%",
            fontsize=11,
            fontweight="bold",
        )
        ax4.set_xlabel("İşlem #")
        ax4.set_ylabel("Net P/L (USDT)")
        ax4.grid(True, alpha=0.25)

        plt.tight_layout()
        fig.savefig(output_path, dpi=140)
        plt.close(fig)
        return output_path

    @staticmethod
    def _plot_plotly_dashboard(result: BacktestResult, output_path: Path) -> Path:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            subplot_titles=("Fiyat & Entry/Exit", "Equity Curve", "Drawdown (%)"),
        )
        sig = result.signals_df
        eq = result.equity_curve

        fig.add_trace(go.Scatter(x=sig["timestamp"], y=sig["close"], name="Close", line=dict(color="#1f2937")), row=1, col=1)
        if result.trades:
            fig.add_trace(
                go.Scatter(
                    x=[t.timestamp for t in result.trades],
                    y=[t.entry_price for t in result.trades],
                    mode="markers",
                    name="Entry",
                    marker=dict(symbol="triangle-up", size=10, color="green"),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[t.exit_time for t in result.trades],
                    y=[t.exit_price for t in result.trades],
                    mode="markers",
                    name="Exit",
                    marker=dict(symbol="triangle-down", size=10, color="red"),
                ),
                row=1,
                col=1,
            )

        fig.add_trace(go.Scatter(x=eq["timestamp"], y=eq["equity"], name="Equity", line=dict(color="#0f766e")), row=2, col=1)
        fig.add_trace(go.Scatter(x=eq["timestamp"], y=eq["drawdown_pct"], name="Drawdown %", fill="tozeroy", line=dict(color="#dc2626")), row=3, col=1)

        fig.update_layout(height=900, title_text="Crypto Bot Performans Raporu", template="plotly_white")
        fig.write_html(str(output_path))
        return output_path
