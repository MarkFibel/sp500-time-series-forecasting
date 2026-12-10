"""
Модуль расчета метрик качества прогнозирования и формирования сводного Leaderboard.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
    y_prev: Sequence[float] | np.ndarray | pd.Series | None = None,
) -> Dict[str, float]:
    """
    Рассчитывает полный спектр метрик для оценки прогноза временного ряда:
    MAE, RMSE, MAPE, sMAPE, R2, Directional Accuracy (DA).

    Args:
        y_true: Истинные фактические значения.
        y_pred: Прогнозные значения модели.
        y_prev: Предыдущие значения y_{t-1} для расчета Directional Accuracy (если y_true - уровни цен).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    # Исключаем возможные NaN
    mask = ~np.isnan(yt) & ~np.isnan(yp)
    yt = yt[mask]
    yp = yp[mask]

    n = len(yt)
    if n == 0:
        return {}

    errors = yt - yp
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    # MAPE (с защитой от деления на 0)
    non_zero = yt != 0
    if np.any(non_zero):
        mape = float(np.mean(np.abs(errors[non_zero] / yt[non_zero])) * 100.0)
    else:
        mape = np.nan

    # sMAPE: 200 * |y - y_hat| / (|y| + |y_hat|)
    denom = np.abs(yt) + np.abs(yp)
    valid_denom = denom > 1e-8
    if np.any(valid_denom):
        smape = float(np.mean(200.0 * np.abs(errors[valid_denom]) / denom[valid_denom]))
    else:
        smape = np.nan

    # Коэффициент детерминации R^2
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    ss_res = np.sum(errors ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0 else np.nan

    # Directional Accuracy (Точность предсказания направления)
    if y_prev is not None:
        yp_prev = np.asarray(y_prev, dtype=float)[mask]
        actual_dir = np.sign(yt - yp_prev)
        pred_dir = np.sign(yp - yp_prev)
        da = float(np.mean(actual_dir == pred_dir) * 100.0)
    else:
        # Если прогнозировались доходности вокруг 0
        actual_dir = np.sign(yt)
        pred_dir = np.sign(yp)
        da = float(np.mean(actual_dir == pred_dir) * 100.0)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape,
        "sMAPE (%)": smape,
        "R2": r2,
        "DA (%)": da,
    }


def build_leaderboard(results_dict: Dict[str, Dict[str, float]], sort_by: str = "RMSE") -> pd.DataFrame:
    """
    Строит упорядоченный DataFrame Leaderboard по словарю метрик моделей.
    """
    rows = []
    for model_name, metrics in results_dict.items():
        row = {"Model": model_name}
        row.update(metrics)
        rows.append(row)

    df_lb = pd.DataFrame(rows)
    ascending = True if sort_by not in ["R2", "DA (%)"] else False
    if sort_by in df_lb.columns:
        df_lb = df_lb.sort_values(by=sort_by, ascending=ascending).reset_index(drop=True)

    return df_lb
