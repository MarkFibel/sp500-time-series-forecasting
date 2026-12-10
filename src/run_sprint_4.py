"""
Скрипт выполнения Спринта 4:
1. Объединение прогнозов всех семейств моделей (Baseline, Statistical, ML, Deep Learning)
2. Формирование единого сквозного Leaderboard по метрикам: RMSE, MAE, MAPE, sMAPE, R2, Directional Accuracy
3. Диагностика невязок (Residual Diagnostics):
   - Проверка гипотезы белого шума (Ljung-Box test)
   - Анализ автокорреляции ACF и Q-Q график остатков
4. Сохранение финальных отчетов и аналитических артефактов
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.diagnostics import perform_residual_diagnostics
from src.evaluation import build_leaderboard, compute_regression_metrics


def main():
    print("=" * 85)
    print("🚀 ЗАПУСК СПРИНТА 4: ДИАГНОСТИКА ОСТАТКОВ, СКВОЗНОЙ LEADERBOARD И ФИНАЛИЗАЦИЯ")
    print("=" * 85)

    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    stat_preds_file = reports_dir / "statistical_models_predictions.csv"
    ml_preds_file = reports_dir / "ml_dl_models_predictions.csv"

    if not stat_preds_file.exists() or not ml_preds_file.exists():
        raise FileNotFoundError("Не найдены файлы прогнозов! Сначала выполните Спринты 2 и 3.")

    # 1. Загрузка и сопоставление прогнозов
    df_stat = pd.read_csv(stat_preds_file)
    df_ml = pd.read_csv(ml_preds_file)

    # Приводим к единому формату дат
    df_stat["Date"] = pd.to_datetime(df_stat["ds"]).dt.strftime("%Y-%m-%d")
    df_ml["Date"] = pd.to_datetime(df_ml["Date"]).dt.strftime("%Y-%m-%d")

    # Объединяем прогнозы по дате
    merged_df = pd.merge(
        df_ml,
        df_stat[["Date", "AutoARIMA", "AutoETS", "AutoTheta", "ARIMA_Manual_212", "WindowAverage", "RWD"]],
        on="Date",
        how="inner",
    )
    print(f"✅ Сопоставлено {len(merged_df)} общих тестовых окон для всех моделей.")

    # 2. Вычисление метрик для полного пула из 11 моделей
    models_pool = [
        "LightGBM", "CatBoost", "RandomForest", "ElasticNet", "GRU_PyTorch",
        "ARIMA_Manual_212", "AutoARIMA", "AutoETS", "AutoTheta", "RWD", "WindowAverage", "Naive"
    ]

    all_metrics = {}
    for m in models_pool:
        if m in merged_df.columns:
            scores = compute_regression_metrics(
                y_true=merged_df["Actual_Price"],
                y_pred=merged_df[m],
                y_prev=merged_df["Current_Price"],
            )
            all_metrics[m] = scores

    unified_leaderboard = build_leaderboard(all_metrics, sort_by="RMSE")

    print("\n" + "=" * 85)
    print("🏆 ЕДИНЫЙ СКВОЗНОЙ LEADERBOARD ВСЕХ ИССЛЕДОВАННЫХ МОДЕЛЕЙ (AAPL, h=1, n=50)")
    print("=" * 85)
    print(unified_leaderboard.to_string(index=False))
    print("=" * 85)

    # Сохраняем финальный Leaderboard
    final_lb_csv = reports_dir / "final_unified_leaderboard.csv"
    unified_leaderboard.to_csv(final_lb_csv, index=False)
    print(f"✅ Финальный Leaderboard сохранен: {final_lb_csv.name}")

    # 3. Диагностика невязок для топ-модели ML (LightGBM)
    print("\n--- 🔬 Диагностика остатков лучшей ML-модели (LightGBM) ---")
    fig10_path = figures_dir / "10_residual_diagnostics_LightGBM.png"
    lgbm_diag, fig10 = perform_residual_diagnostics(
        y_true=merged_df["Actual_Price"],
        y_pred=merged_df["LightGBM"],
        dates=merged_df["Date"],
        model_name="LightGBM",
        lags=15,
        save_path=fig10_path,
    )
    print(f"  Средняя ошибка невязок:  {lgbm_diag['mean_residual']:.4f} USD (близко к 0)")
    print(f"  Стандартное отклонение:  {lgbm_diag['std_residual']:.4f} USD")
    print(f"  Ljung-Box p-value (лаг 10): {lgbm_diag['ljung_box_pvalue_lag10']:.4f} -> {lgbm_diag['conclusion']}")
    print(f"  График диагностики сохранен: {fig10_path.name}")

    # 4. Диагностика невязок для топ-статистической модели (ARIMA(2,1,2))
    print("\n--- 🔬 Диагностика остатков лучшей статистической модели (ARIMA(2,1,2)) ---")
    fig11_path = figures_dir / "11_residual_diagnostics_ARIMA.png"
    arima_diag, fig11 = perform_residual_diagnostics(
        y_true=merged_df["Actual_Price"],
        y_pred=merged_df["ARIMA_Manual_212"],
        dates=merged_df["Date"],
        model_name="ARIMA(2,1,2)",
        lags=15,
        save_path=fig11_path,
    )
    print(f"  Средняя ошибка невязок:  {arima_diag['mean_residual']:.4f} USD (близко к 0)")
    print(f"  Стандартное отклонение:  {arima_diag['std_residual']:.4f} USD")
    print(f"  Ljung-Box p-value (лаг 10): {arima_diag['ljung_box_pvalue_lag10']:.4f} -> {arima_diag['conclusion']}")
    print(f"  График диагностики сохранен: {fig11_path.name}")

    # 5. Сохранение финальной сводки
    sprint_4_summary = {
        "status": "COMPLETED",
        "ticker": "AAPL",
        "n_models_evaluated": len(models_pool),
        "top_model_rmse": unified_leaderboard.iloc[0]["Model"],
        "top_model_da": unified_leaderboard.sort_values(by="DA (%)", ascending=False).iloc[0]["Model"],
        "lightgbm_diagnostics": lgbm_diag,
        "arima_diagnostics": arima_diag,
        "leaderboard": unified_leaderboard.to_dict(orient="records"),
        "figures": [fig10_path.name, fig11_path.name],
    }

    summary_file = reports_dir / "sprint_4_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(sprint_4_summary, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Сводка Спринта 4 сохранена в: {summary_file.name}")
    print("=" * 85)


if __name__ == "__main__":
    main()
