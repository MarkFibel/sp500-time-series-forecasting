"""
Модуль диагностики невязок (Residual Diagnostics) для оценки надежности моделей.
Реализует:
1. Тест Льюнга-Бокса (Ljung-Box test) на проверку гипотезы белого шума (White Noise).
2. Анализ автокорреляции остатков (ACF невязок).
3. Проверку нормальности невязок (Q-Q plot, асимметрия, эксцесс, тест Харке-Бера).
4. Комплексную 4-панельную визуализацию диагностики качества невязок.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

logger = logging.getLogger(__name__)


def perform_residual_diagnostics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    dates: pd.Series | np.ndarray,
    model_name: str = "LightGBM",
    lags: int = 15,
    save_path: str | Path | None = None,
) -> Tuple[Dict[str, Any], plt.Figure]:
    """
    Выполняет комплексный диагностический анализ остатков:
    epsilon_t = y_true - y_pred.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    dt = pd.to_datetime(dates)

    residuals = yt - yp
    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals))
    skew_res = float(stats.skew(residuals))
    kurt_res = float(stats.kurtosis(residuals, fisher=True))
    jb_stat, jb_pval = stats.jarque_bera(residuals)

    # Тест Льюнга-Бокса на лагах 5 и 10
    lb_df = acorr_ljungbox(residuals, lags=[5, 10, lags], return_df=True)
    lb_pval_5 = float(lb_df.loc[5, "lb_pvalue"])
    lb_pval_10 = float(lb_df.loc[10, "lb_pvalue"])
    lb_pval_max = float(lb_df.loc[lags, "lb_pvalue"])

    is_white_noise = bool(lb_pval_10 > 0.05)

    diag_metrics = {
        "model_name": model_name,
        "mean_residual": mean_res,
        "std_residual": std_res,
        "skewness": skew_res,
        "kurtosis": kurt_res,
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_pvalue": float(jb_pval),
        "ljung_box_pvalue_lag5": lb_pval_5,
        "ljung_box_pvalue_lag10": lb_pval_10,
        "ljung_box_pvalue_max": lb_pval_max,
        "is_white_noise": is_white_noise,
        "conclusion": "Остатки являются белым шумом (автокорреляция отсутствует, p > 0.05)" if is_white_noise else "Присутствует автокорреляция в остатках (p <= 0.05)",
    }

    # 4-панельная визуализация
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. График невязок во времени
    axes[0, 0].plot(dt, residuals, "o-", color="#1f77b4", ms=3.5, lw=1.2)
    axes[0, 0].axhline(0, color="black", lw=1.2, ls="--")
    axes[0, 0].axhline(mean_res + 2 * std_res, color="red", lw=1.0, ls=":", label="$\\pm 2\\sigma$")
    axes[0, 0].axhline(mean_res - 2 * std_res, color="red", lw=1.0, ls=":")
    axes[0, 0].set_title(f"Невязки $\\epsilon_t$ во времени ({model_name})", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Ошибка (USD)", fontsize=10)
    axes[0, 0].legend(loc="upper right")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Гистограмма + KDE
    axes[0, 1].hist(residuals, bins=20, density=True, alpha=0.6, color="#2ca02c", edgecolor="white")
    x_range = np.linspace(np.min(residuals), np.max(residuals), 200)
    axes[0, 1].plot(x_range, stats.norm.pdf(x_range, mean_res, std_res), "r--", lw=1.8, label="Нормальное $\\mathcal{N}$")
    axes[0, 1].set_title("Распределение невязок", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Ошибка (USD)", fontsize=10)
    axes[0, 1].legend(loc="upper right")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Q-Q plot
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].get_lines()[0].set_color("#1f77b4")
    axes[1, 0].get_lines()[1].set_color("red")
    axes[1, 0].set_title("Q–Q Plot невязок", fontsize=11, fontweight="bold")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. ACF невязок
    plot_acf(residuals, ax=axes[1, 1], lags=lags, alpha=0.05, color="#1f77b4")
    axes[1, 1].set_title(f"ACF невязок (Ljung-Box p(10)={lb_pval_10:.3f})", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Лаг", fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return diag_metrics, fig
