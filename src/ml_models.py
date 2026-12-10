"""
Модуль машинного обучения (Machine Learning) для прогнозирования временных рядов финансовых активов.
Реализует:
1. Модели градиентного бустинга и ансамблей: LightGBM, CatBoost, Random Forest, ElasticNet.
2. Протокол Walk-Forward бэктестинга без утечек данных (StandardScaler обучается только на Train).
3. Квантификацию неопределенности: конформные доверительные интервалы (Conformal Prediction 80% и 95%).
4. Анализ важности признаков (Feature Importance).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import catboost as cb
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from src.evaluation import build_leaderboard, compute_regression_metrics

logger = logging.getLogger(__name__)


def prepare_feature_columns(df: pd.DataFrame) -> List[str]:
    """Отбирает только числовые модельные признаки, исключая метаданные и целевые колонки."""
    exclude_cols = {
        "Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume",
        "Target_Next_Return", "Target_Next_Price", "Target_Next_Direction",
        "Return", "Log_Return"
    }
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    return feature_cols


def compute_conformal_quantile(
    y_calib_true: np.ndarray,
    y_calib_pred: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """
    Рассчитывает квантиль невязок для конформного интервала с уровнем доверия 1 - alpha:
    s_i = |y_i - y_hat_i|
    q = quantile_{1 - alpha}(s, (n+1)(1-alpha)/n)
    """
    scores = np.abs(y_calib_true - y_calib_pred)
    n = len(scores)
    if n == 0:
        return 0.0
    # Скорректированный уровень квантиля для конечной выборки
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    quantile_val = float(np.quantile(scores, q_level))
    return quantile_val


def run_ml_walk_forward_backtest(
    features_df: pd.DataFrame,
    ticker: str = "AAPL",
    n_windows: int = 50,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.Series]]:
    """
    Выполняет последовательный Walk-Forward бэктестинг для ML-моделей:
    LightGBM, CatBoost, Random Forest, ElasticNet.

    Модели обучаются прогнозировать логарифмическую доходность следующего дня Target_Next_Return,
    после чего прогноз цены восстанавливается: P_{t+1} = P_t * exp(r_{t+1}).
    """
    logger.info(f"Запуск ML Walk-Forward бэктестинга ({n_windows} окон) для {ticker}...")

    df = features_df.sort_values(by="Date").reset_index(drop=True)
    feature_cols = prepare_feature_columns(df)
    logger.info(f"Используется {len(feature_cols)} входных признаков.")

    total_len = len(df)
    start_test_idx = total_len - n_windows

    # Модели для сопоставления (n_jobs=1 для потокобезопасности на macOS)
    models_config = {
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        ),
        "CatBoost": cb.CatBoostRegressor(
            iterations=120,
            learning_rate=0.03,
            depth=4,
            l2_leaf_reg=4,
            random_seed=42,
            thread_count=1,
            verbose=False,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=5,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=1,
        ),
        "ElasticNet": ElasticNet(
            alpha=0.005,
            l1_ratio=0.5,
            random_state=42,
            max_iter=2000,
        ),
    }

    predictions = {name: [] for name in models_config}
    actual_prices = []
    actual_returns = []
    prev_prices = []
    test_dates = []

    # Конформные полосы для LightGBM
    lgb_lower_80 = []
    lgb_upper_80 = []
    lgb_lower_95 = []
    lgb_upper_95 = []

    feature_importances = {"LightGBM": np.zeros(len(feature_cols)), "CatBoost": np.zeros(len(feature_cols))}

    for i in range(n_windows):
        curr_test_idx = start_test_idx + i
        
        train_df = df.iloc[:curr_test_idx]
        test_row = df.iloc[curr_test_idx]

        X_train_raw = train_df[feature_cols].values
        y_train_return = train_df["Target_Next_Return"].values

        X_test_raw = test_row[feature_cols].values.reshape(1, -1)
        actual_price = float(test_row["Target_Next_Price"])
        current_price = float(test_row["Adj Close"])
        actual_return = float(test_row["Target_Next_Return"])

        # Масштабирование: fit строго на train
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        test_dates.append(test_row["Date"])
        actual_prices.append(actual_price)
        actual_returns.append(actual_return)
        prev_prices.append(current_price)

        # Калибровочный сегмент для конформного прогнозирования (последние 20% train)
        calib_size = max(30, int(len(train_df) * 0.2))
        calib_X = X_train_scaled[-calib_size:]
        calib_y = y_train_return[-calib_size:]
        proper_train_X = X_train_scaled[:-calib_size]
        proper_train_y = y_train_return[:-calib_size]

        for name, model in models_config.items():
            model.fit(X_train_scaled, y_train_return)
            pred_return = float(model.predict(X_test_scaled)[0])
            pred_price = current_price * np.exp(pred_return)
            predictions[name].append(pred_price)

            # Накапливаем важность признаков
            if name == "LightGBM" and hasattr(model, "feature_importances_"):
                feature_importances["LightGBM"] += model.feature_importances_
            elif name == "CatBoost" and hasattr(model, "get_feature_importance"):
                feature_importances["CatBoost"] += model.get_feature_importance()

            # Конформные интервалы для LightGBM
            if name == "LightGBM":
                model_calib = lgb.LGBMRegressor(
                    n_estimators=100, learning_rate=0.03, max_depth=4,
                    num_leaves=15, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=1, verbose=-1,
                )
                model_calib.fit(proper_train_X, proper_train_y)
                calib_preds = model_calib.predict(calib_X)
                
                # Переводим калибровочные невязки в цены
                calib_prices_true = train_df["Adj Close"].iloc[-calib_size:].values * np.exp(calib_y)
                calib_prices_pred = train_df["Adj Close"].iloc[-calib_size:].values * np.exp(calib_preds)

                q80 = compute_conformal_quantile(calib_prices_true, calib_prices_pred, alpha=0.20)
                q95 = compute_conformal_quantile(calib_prices_true, calib_prices_pred, alpha=0.05)

                lgb_lower_80.append(pred_price - q80)
                lgb_upper_80.append(pred_price + q80)
                lgb_lower_95.append(pred_price - q95)
                lgb_upper_95.append(pred_price + q95)

    # Нормализуем важность признаков
    fi_dict = {}
    for m_name in ["LightGBM", "CatBoost"]:
        fi_s = pd.Series(feature_importances[m_name] / n_windows, index=feature_cols).sort_values(ascending=False)
        fi_dict[m_name] = fi_s

    # Формируем DataFrame прогнозов
    res_df = pd.DataFrame({
        "Date": test_dates,
        "Actual_Price": actual_prices,
        "Current_Price": prev_prices,
        "Actual_Return": actual_returns,
        "LGBM_Lower_80": lgb_lower_80,
        "LGBM_Upper_80": lgb_upper_80,
        "LGBM_Lower_95": lgb_lower_95,
        "LGBM_Upper_95": lgb_upper_95,
    })
    for name in models_config:
        res_df[name] = predictions[name]

    # Добавляем эталонный Naive прогноз для прямого сопоставления
    res_df["Naive"] = res_df["Current_Price"]

    # Расчет метрик качества
    all_evaluated = list(models_config.keys()) + ["Naive"]
    metrics_dict = {}
    for m in all_evaluated:
        m_scores = compute_regression_metrics(
            y_true=res_df["Actual_Price"],
            y_pred=res_df[m],
            y_prev=res_df["Current_Price"],
        )
        metrics_dict[m] = m_scores

    leaderboard = build_leaderboard(metrics_dict, sort_by="RMSE")
    logger.info("ML бэктестинг успешно завершен.")
    return res_df, leaderboard, fi_dict


def plot_ml_forecasts_and_intervals(
    cv_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    ticker: str = "AAPL",
    save_forecast_path: str | Path | None = None,
    save_intervals_path: str | Path | None = None,
) -> Tuple[plt.Figure, plt.Figure]:
    """Визуализирует прогнозы ML-моделей и конформные доверительные интервалы."""
    dates = pd.to_datetime(cv_df["Date"])
    y_true = cv_df["Actual_Price"]

    # 1. Сравнение прогнозов
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.2]})
    ax1.plot(dates, y_true, label=f"Факт ({ticker})", color="black", lw=2.2, zorder=5)

    colors = {"LightGBM": "#1f77b4", "CatBoost": "#ff7f0e", "RandomForest": "#2ca02c", "ElasticNet": "#9467bd", "Naive": "#7f7f7f"}
    for m in ["LightGBM", "CatBoost", "RandomForest", "Naive"]:
        if m in cv_df.columns:
            rmse_val = leaderboard_df.loc[leaderboard_df["Model"] == m, "RMSE"].values[0]
            da_val = leaderboard_df.loc[leaderboard_df["Model"] == m, "DA (%)"].values[0]
            ax1.plot(dates, cv_df[m], label=f"{m} (RMSE={rmse_val:.2f}, DA={da_val:.1f}%)",
                     color=colors.get(m, "blue"), lw=1.5, ls="--")

    ax1.set_title(f"Walk-Forward бэктестинг ML-моделей для {ticker} (Горизонт h=1)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Цена котировки (USD)", fontsize=11)
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(True, alpha=0.3)

    best_ml = leaderboard_df[leaderboard_df["Model"] != "Naive"]["Model"].iloc[0]
    ax2.plot(dates, y_true - cv_df[best_ml], label=f"Невязки {best_ml}", color=colors.get(best_ml, "blue"), lw=1.2)
    ax2.axhline(0, color="black", lw=1.0, ls=":")
    ax2.set_title(f"Ошибки прогнозирования лучшей ML-модели ({best_ml})", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Ошибка (USD)", fontsize=10)
    ax2.set_xlabel("Дата", fontsize=10)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_forecast_path:
        Path(save_forecast_path).parent.mkdir(parents=True, exist_ok=True)
        fig1.savefig(save_forecast_path, dpi=300, bbox_inches="tight")

    # 2. Конформные доверительные интервалы 80% и 95%
    fig2, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates, y_true, "ko-", ms=3, label=f"Факт ({ticker})", zorder=6)
    ax.plot(dates, cv_df["LightGBM"], "b--", lw=1.5, label="Точечный прогноз LightGBM", zorder=5)

    ax.fill_between(dates, cv_df["LGBM_Lower_95"], cv_df["LGBM_Upper_95"], color="#9ecae1", alpha=0.4, label="95% Конформный интервал")
    ax.fill_between(dates, cv_df["LGBM_Lower_80"], cv_df["LGBM_Upper_80"], color="#3182bd", alpha=0.3, label="80% Конформный интервал")

    # Расчет эмпирического покрытия
    cov_80 = np.mean((y_true >= cv_df["LGBM_Lower_80"]) & (y_true <= cv_df["LGBM_Upper_80"])) * 100.0
    cov_95 = np.mean((y_true >= cv_df["LGBM_Lower_95"]) & (y_true <= cv_df["LGBM_Upper_95"])) * 100.0

    ax.set_title(f"Конформные интервалы прогнозирования (LightGBM): 80% (факт. покрытие {cov_80:.1f}%), 95% (факт. покрытие {cov_95:.1f}%)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Цена (USD)", fontsize=11)
    ax.set_xlabel("Дата", fontsize=11)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_intervals_path:
        Path(save_intervals_path).parent.mkdir(parents=True, exist_ok=True)
        fig2.savefig(save_intervals_path, dpi=300, bbox_inches="tight")

    return fig1, fig2


def plot_feature_importance_top(
    fi_dict: Dict[str, pd.Series],
    top_n: int = 15,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Визуализирует топ-15 наиболее значимых признаков по оценке моделей градиентного бустинга."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    if "LightGBM" in fi_dict:
        top_lgb = fi_dict["LightGBM"].head(top_n)
        ax1.barh(range(len(top_lgb)), top_lgb.values, color="#1f77b4", align="center")
        ax1.set_yticks(range(len(top_lgb)))
        ax1.set_yticklabels(top_lgb.index, fontsize=9)
        ax1.invert_yaxis()
        ax1.set_title("Топ признаков LightGBM (Split Importance)", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Важность", fontsize=10)
        ax1.grid(True, alpha=0.3)

    if "CatBoost" in fi_dict:
        top_cb = fi_dict["CatBoost"].head(top_n)
        ax2.barh(range(len(top_cb)), top_cb.values, color="#ff7f0e", align="center")
        ax2.set_yticks(range(len(top_cb)))
        ax2.set_yticklabels(top_cb.index, fontsize=9)
        ax2.invert_yaxis()
        ax2.set_title("Топ признаков CatBoost (Feature Importance)", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Важность (%)", fontsize=10)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
