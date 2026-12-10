"""
Модуль визуализации данных и статистических результатов для анализа временных рядов.
Создает публикационного качества графики динамики котировок, скользящих средних,
распределений доходностей, STL-декомпозиции, ACF и PACF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Базовый стиль графиков
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_price_and_volume(
    df: pd.DataFrame,
    ticker: str = "SPY",
    price_col: str = "Adj Close",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Визуализирует график цены, скользящих средних и объемов торгов."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(df["Date"], df[price_col], label=f"{ticker} {price_col}", color="#1f77b4", lw=1.5)
    if "SMA_20" in df.columns:
        ax1.plot(df["Date"], df["SMA_20"], label="SMA 20", color="#ff7f0e", lw=1.2, ls="--")
    if "SMA_50" in df.columns:
        ax1.plot(df["Date"], df["SMA_50"], label="SMA 50", color="#2ca02c", lw=1.2, ls="--")
    if "SMA_200" in df.columns:
        ax1.plot(df["Date"], df["SMA_200"], label="SMA 200", color="#d62728", lw=1.4)

    ax1.set_title(f"Динамика котировок {ticker} со скользящими средними (2018–2026)", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Цена (USD)", fontsize=11)
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, alpha=0.3)

    if "Volume" in df.columns:
        ax2.bar(df["Date"], df["Volume"] / 1e6, color="#7f7f7f", alpha=0.6, width=1.0)
        ax2.set_ylabel("Объем (млн)", fontsize=11)
        ax2.set_xlabel("Дата", fontsize=11)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_return_distribution(
    returns: pd.Series,
    ticker: str = "SPY",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Визуализирует гистограмму распределения доходностей с наложением теоретической
    нормальной плотности и Q-Q plot для демонстрации эффекта «тяжелых хвостов».
    """
    clean_r = returns.dropna()
    mu, sigma = clean_r.mean(), clean_r.std()
    skew_val = stats.skew(clean_r)
    kurt_val = stats.kurtosis(clean_r, fisher=True)
    jb_stat, jb_pval = stats.jarque_bera(clean_r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 1. Гистограмма + KDE + Normal PDF
    count, bins, _ = ax1.hist(clean_r, bins=60, density=True, alpha=0.6, color="#4c72b0", edgecolor="white")
    x = np.linspace(clean_r.min(), clean_r.max(), 300)
    ax1.plot(x, stats.norm.pdf(x, mu, sigma), "r--", lw=2, label="Теоретическое норм. распр.")
    
    # KDE
    kde = stats.gaussian_kde(clean_r)
    ax1.plot(x, kde(x), "navy", lw=1.8, label="Эмпирическая плотность (KDE)")

    stats_text = (
        f"Mean: {mu:.4f}\n"
        f"Std: {sigma:.4f}\n"
        f"Skew: {skew_val:.2f}\n"
        f"Kurtosis: {kurt_val:.2f} (тяжелые хвосты)\n"
        f"JB-stat: {jb_stat:.1f} (p={jb_pval:.2e})"
    )
    ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, verticalalignment="top",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#cccccc"))

    ax1.set_title(f"Распределение лог-доходностей {ticker}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Логарифмическая доходность $r_t$", fontsize=10)
    ax1.set_ylabel("Плотность вероятности", fontsize=10)
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # 2. Q-Q plot
    stats.probplot(clean_r, dist="norm", plot=ax2)
    ax2.get_lines()[0].set_color("#4c72b0")
    ax2.get_lines()[0].set_markersize(4.0)
    ax2.get_lines()[1].set_color("red")
    ax2.set_title("Q–Q Plot против нормального распределения", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Теоретические квантили", fontsize=10)
    ax2.set_ylabel("Эмпирические квантили", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_stationarity_comparison(
    price_series: pd.Series,
    return_series: pd.Series,
    dates: pd.Series,
    ticker: str = "SPY",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Сопоставляет исходный нестационарный ряд цен и стационарный ряд лог-доходностей."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    # Цены
    ax1.plot(dates, price_series, color="#1f77b4", lw=1.4)
    ax1.set_title(f"Исходный ценовой ряд {ticker} (Нестационарный тренд)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Цена (USD)", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Доходности
    ax2.plot(dates, return_series, color="#2ca02c", lw=0.9, alpha=0.85)
    ax2.axhline(0, color="black", lw=0.8, ls="--")
    ax2.set_title("Ряд первых разностей / лог-доходностей (Стационарен относительно среднего)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Лог-доходность", fontsize=10)
    ax2.set_xlabel("Дата", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_acf_pacf_analysis(
    series: pd.Series,
    title_prefix: str = "Ряд",
    lags: int = 35,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Строит графики ACF и PACF с доверительными полосами 95%."""
    clean_s = series.dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    plot_acf(clean_s, ax=ax1, lags=lags, alpha=0.05, color="#1f77b4")
    ax1.set_title(f"ACF (Автокорреляция) — {title_prefix}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Лаг (дней)", fontsize=10)
    ax1.set_ylabel("Корреляция", fontsize=10)
    ax1.grid(True, alpha=0.3)

    plot_pacf(clean_s, ax=ax2, lags=lags, alpha=0.05, color="#2ca02c", method="ywm")
    ax2.set_title(f"PACF (Частная автокорреляция) — {title_prefix}", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Лаг (дней)", fontsize=10)
    ax2.set_ylabel("Частная корреляция", fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_stl_decomposition(
    stl_result: Any,
    dates: Sequence[Any],
    ticker: str = "SPY",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Визуализирует компоненты STL-декомпозиции (Observed, Trend, Seasonal, Residual)."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)

    axes[0].plot(dates, stl_result.observed, color="#1f77b4", lw=1.2)
    axes[0].set_ylabel("Observed", fontsize=10)
    axes[0].set_title(f"STL-декомпозиция котировок {ticker}", fontsize=13, fontweight="bold")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dates, stl_result.trend, color="#ff7f0e", lw=1.4)
    axes[1].set_ylabel("Trend", fontsize=10)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(dates, stl_result.seasonal, color="#2ca02c", lw=1.0)
    axes[2].set_ylabel("Seasonal", fontsize=10)
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(dates, stl_result.resid, color="#d62728", lw=0.8, alpha=0.8)
    axes[3].axhline(0, color="black", lw=0.8, ls="--")
    axes[3].set_ylabel("Residual", fontsize=10)
    axes[3].set_xlabel("Дата", fontsize=10)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
