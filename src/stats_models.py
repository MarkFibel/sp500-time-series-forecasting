"""
Модуль статистического моделирования и сравнительного бэктестинга временных рядов.
Реализует:
1. Базовые эталоны (Naive, Moving Average, Random Walk with Drift).
2. Семейство статистических моделей (AutoARIMA, AutoETS, AutoTheta, ARIMA(2,1,2)).
3. Валидацию без утечек данных: Walk-Forward Validation (Rolling Origin).
4. Расчет метрик качества и визуализацию прогнозов.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoARIMA,
    AutoETS,
    AutoTheta,
    Naive,
    RandomWalkWithDrift,
    WindowAverage,
)
from statsmodels.tsa.arima.model import ARIMA

from src.evaluation import build_leaderboard, compute_regression_metrics

logger = logging.getLogger(__name__)


def run_statistical_backtest(
    df: pd.DataFrame,
    ticker: str = "AAPL",
    target_col: str = "Adj Close",
    n_windows: int = 50,
    h: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Выполняет Walk-Forward Cross Validation (скользящее окно) для пула статистических моделей.

    Args:
        df: DataFrame с колонками ['Date', target_col].
        ticker: Название исследуемого актива.
        target_col: Имя целевой переменной котировок (по умолчанию 'Adj Close').
        n_windows: Количество шагов (торговых дней) в тестовом окне бэктестинга.
        h: Горизонт прогнозирования на каждом шаге (по умолчанию 1 день).

    Returns:
        (cv_results_df, leaderboard_df)
    """
    logger.info(f"Запуск Walk-Forward бэктестинга для {ticker} ({n_windows} окон, h={h})...")
    
    clean_df = df.dropna(subset=[target_col]).copy()
    clean_df["Date"] = pd.to_datetime(clean_df["Date"])
    clean_df = clean_df.sort_values(by="Date").reset_index(drop=True)

    # Формируем панельный формат данных для StatsForecast
    panel_df = pd.DataFrame({
        "unique_id": ticker,
        "ds": clean_df["Date"],
        "y": clean_df[target_col].astype(float),
    })

    # Набор статистических моделей и бейзлайнов
    models = [
        Naive(),                                        # Бейзлайн 1: вчерашняя цена (Случайное блуждание)
        WindowAverage(window_size=5),                   # Бейзлайн 2: Скользящее среднее SMA(5)
        RandomWalkWithDrift(),                          # Бейзлайн 3: Случайное блуждание с дрейфом
        AutoARIMA(max_p=2, max_q=2, seasonal=False),   # Статистика 1: Авто-ARIMA
        AutoETS(model="ZZN"),                           # Статистика 2: Экспоненциальное сглаживание State-Space
        AutoTheta(),                                    # Статистика 3: Метод Тета
    ]

    sf = StatsForecast(models=models, freq="B", n_jobs=-1)
    
    # Запуск кросс-валидации по скользящему окну
    cv_res = sf.cross_validation(
        df=panel_df,
        h=h,
        step_size=1,
        n_windows=n_windows,
    )
    cv_res = cv_res.reset_index(drop=True)

    # Добавляем модель ручной ARIMA(2,1,2) через statsmodels
    logger.info("Оценка ручной спецификации ARIMA(2,1,2) на тех же скользящих окнах...")
    arima_preds = []
    total_len = len(panel_df)
    start_test_idx = total_len - n_windows
    
    for i in range(n_windows):
        train_slice = panel_df["y"].iloc[:start_test_idx + i]
        try:
            mod = ARIMA(train_slice, order=(2, 1, 2))
            res = mod.fit()
            pred = float(res.forecast(steps=1).iloc[0])
        except Exception:
            # Fallback на последнее значение при расходимости оптимизации
            pred = float(train_slice.iloc[-1])
        arima_preds.append(pred)

    cv_res["ARIMA_Manual_212"] = arima_preds

    # Предыдущие значения цены y_{t-1} для точного расчета Directional Accuracy
    # (в StatsForecast в cv_res каждый ряд идет со своим cutoff)
    prev_prices = []
    for cutoff_date in cv_res["cutoff"]:
        prev_val = panel_df.loc[panel_df["ds"] == cutoff_date, "y"].values
        if len(prev_val) > 0:
            prev_prices.append(float(prev_val[0]))
        else:
            prev_prices.append(np.nan)
    cv_res["y_prev"] = prev_prices

    # Расчет метрик качества для каждой модели
    evaluated_models = ["Naive", "WindowAverage", "RWD", "AutoARIMA", "AutoETS", "AutoTheta", "ARIMA_Manual_212"]
    metrics_dict = {}

    for m in evaluated_models:
        if m in cv_res.columns:
            m_scores = compute_regression_metrics(
                y_true=cv_res["y"],
                y_pred=cv_res[m],
                y_prev=cv_res["y_prev"],
            )
            metrics_dict[m] = m_scores

    leaderboard = build_leaderboard(metrics_dict, sort_by="RMSE")
    logger.info("Бэктестинг успешно завершен. Leaderboard сформирован.")
    return cv_res, leaderboard


def plot_statistical_forecast_results(
    cv_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    ticker: str = "AAPL",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Визуализирует сопоставление фактических цен и прогнозов лучших статистических моделей."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.2]})

    dates = pd.to_datetime(cv_df["ds"])
    y_true = cv_df["y"]

    # 1. График цен и прогнозов
    ax1.plot(dates, y_true, label=f"Факт ({ticker})", color="black", lw=2.2, zorder=5)

    colors = {
        "Naive": "#7f7f7f",
        "WindowAverage": "#ff7f0e",
        "RWD": "#8c564b",
        "AutoARIMA": "#1f77b4",
        "AutoETS": "#2ca02c",
        "AutoTheta": "#9467bd",
        "ARIMA_Manual_212": "#d62728",
    }

    # Выбираем топ-4 модели из Leaderboard
    top_models = leaderboard_df["Model"].head(4).tolist()
    for m in top_models:
        if m in cv_df.columns:
            ax1.plot(dates, cv_df[m], label=f"{m} (RMSE={leaderboard_df.loc[leaderboard_df['Model']==m, 'RMSE'].values[0]:.2f})",
                     color=colors.get(m, "blue"), lw=1.5, ls="--")

    ax1.set_title(f"Walk-Forward бэктестинг статистических моделей для {ticker} (Горизонт h=1)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Цена котировки (USD)", fontsize=11)
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, alpha=0.3)

    # 2. График ошибок (невязок) топ-моделей
    best_model = leaderboard_df["Model"].iloc[0]
    best_residuals = y_true - cv_df[best_model]
    ax2.plot(dates, best_residuals, label=f"Невязки {best_model}", color=colors.get(best_model, "blue"), lw=1.2)
    ax2.axhline(0, color="black", lw=1.0, ls=":")

    ax2.set_title(f"Ошибки прогнозирования лучшей модели ({best_model})", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Ошибка (USD)", fontsize=10)
    ax2.set_xlabel("Дата прогноза", fontsize=10)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
