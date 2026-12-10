"""
Модуль разведочного анализа данных (EDA), тестирования стационарности
и декомпозиции временных рядов.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose, STL

logger = logging.getLogger(__name__)


def compute_distribution_metrics(series: pd.Series) -> Dict[str, float]:
    """
    Рассчитывает ключевые описательные и эконометрические статистики числового ряда:
    среднее, медиана, стандартное отклонение, асимметрия, эксцесс, тест Харке-Бера.
    """
    clean_s = series.dropna()
    jb_stat, jb_pvalue = stats.jarque_bera(clean_s)
    
    # Эксцесс по Фишеру (нормальное = 0)
    fisher_kurtosis = float(stats.kurtosis(clean_s, fisher=True))
    skewness = float(stats.skew(clean_s))

    return {
        "count": float(len(clean_s)),
        "mean": float(clean_s.mean()),
        "std": float(clean_s.std()),
        "median": float(clean_s.median()),
        "min": float(clean_s.min()),
        "max": float(clean_s.max()),
        "skewness": skewness,
        "kurtosis": fisher_kurtosis,
        "jarque_bera_stat": float(jb_stat),
        "jarque_bera_pvalue": float(jb_pvalue),
        "is_normal_5pct": bool(jb_pvalue > 0.05),
    }


def test_stationarity_adf(
    series: pd.Series,
    regression: str = "c",
    maxlag: int | None = None,
) -> Dict[str, Any]:
    """
    Проводит расширенный тест Дики-Фуллера (ADF test).
    H0: Ряд нестационарен (имеет единичный корень).
    H1: Ряд стационарен.
    """
    clean_s = series.dropna()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_res = adfuller(clean_s, regression=regression, maxlag=maxlag, autolag="AIC")
    
    stat, pval, usedlag, nobs, crit_vals, icbest = adf_res
    is_stationary = bool(pval < 0.05)
    
    return {
        "test": "ADF",
        "statistic": float(stat),
        "pvalue": float(pval),
        "usedlag": int(usedlag),
        "nobs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit_vals.items()},
        "is_stationary": is_stationary,
        "conclusion": "Стационарен (H0 отвергнута, p < 0.05)" if is_stationary else "Нестационарен (H0 не отвергнута, p >= 0.05)",
    }


def test_stationarity_kpss(
    series: pd.Series,
    regression: str = "c",
) -> Dict[str, Any]:
    """
    Проводит тест KPSS (Kwiatkowski-Phillips-Schmidt-Shin).
    H0: Ряд стационарен (вокруг уровня или тренда).
    H1: Ряд нестационарен (имеет единичный корень).
    """
    clean_s = series.dropna()
    # statsmodels выдает warning если pval выходит за пределы таблицы
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, lags, crit_vals = kpss(clean_s, regression=regression, nlags="auto")

    is_stationary = bool(pval >= 0.05)
    
    return {
        "test": "KPSS",
        "statistic": float(stat),
        "pvalue": float(pval),
        "lags": int(lags),
        "critical_values": {k: float(v) for k, v in crit_vals.items()},
        "is_stationary": is_stationary,
        "conclusion": "Стационарен (H0 не отвергнута, p >= 0.05)" if is_stationary else "Нестационарен (H0 отвергнута, p < 0.05)",
    }


def evaluate_series_stationarity(series: pd.Series, series_name: str = "Series") -> Dict[str, Any]:
    """
    Выполняет комплексную проверку стационарности, сопоставляя тесты ADF и KPSS.
    Формирует эконометрический диагноз.
    """
    adf_out = test_stationarity_adf(series)
    kpss_out = test_stationarity_kpss(series)
    
    adf_stat = adf_out["is_stationary"]
    kpss_stat = kpss_out["is_stationary"]
    
    if adf_stat and kpss_stat:
        diag = "Строго стационарный ряд (ADF: стационарен, KPSS: стационарен)"
        order_of_integration = "I(0)"
    elif (not adf_stat) and (not kpss_stat):
        diag = "Нестационарный ряд с единичным корнем (ADF: нестационарен, KPSS: нестационарен)"
        order_of_integration = "I(1) или выше"
    elif (not adf_stat) and kpss_stat:
        diag = "Слабая нестационарность / тренд-стационарность (ADF: нестационарен, KPSS: стационарен)"
        order_of_integration = "Тренд-стационарен"
    else:
        diag = "Пограничный случай / разрывы в структуре (ADF: стационарен, KPSS: нестационарен)"
        order_of_integration = "I(0) с структурными сдвигами"

    return {
        "series_name": series_name,
        "adf": adf_out,
        "kpss": kpss_out,
        "diagnosis": diag,
        "order_of_integration": order_of_integration,
    }


def perform_stl_decomposition(
    series: pd.Series,
    period: int = 5,
    seasonal: int = 7,
    robust: bool = True,
) -> Any:
    """
    Выполняет робастную STL-декомпозицию временного ряда:
    Y_t = Trend_t + Seasonal_t + Residual_t.
    """
    clean_s = series.dropna()
    res = STL(clean_s, period=period, seasonal=seasonal, robust=robust).fit()
    return res


def compute_correlations(
    series: pd.Series,
    nlags: int = 40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Рассчитывает значения автокорреляционной функции (ACF) и
    частной автокорреляционной функции (PACF) вместе с доверительными интервалами.
    """
    clean_s = series.dropna()
    acf_vals, acf_confint = acf(clean_s, nlags=nlags, alpha=0.05)
    pacf_vals, pacf_confint = pacf(clean_s, nlags=nlags, alpha=0.05, method="ywm")
    return acf_vals, acf_confint, pacf_vals, pacf_confint
