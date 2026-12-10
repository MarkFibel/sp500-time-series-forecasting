"""
Скрипт выполнения Спринта 3:
1. Машинное обучение: LightGBM, CatBoost, Random Forest, ElasticNet
2. Глубокое обучение: PyTorch GRU рекуррентная модель
3. Конформное прогнозирование (Conformal Prediction Intervals 80% и 95%)
4. Анализ значимости признаков (Feature Importance)
5. Сводный Leaderboard моделей и визуализации
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.dl_models import run_dl_walk_forward_backtest
from src.evaluation import build_leaderboard, compute_regression_metrics
from src.ml_models import (
    plot_feature_importance_top,
    plot_ml_forecasts_and_intervals,
    run_ml_walk_forward_backtest,
)


def main():
    print("=" * 80)
    print("🚀 ЗАПУСК СПРИНТА 3: MACHINE LEARNING, DEEP LEARNING И КОНФОРМНЫЕ ИНТЕРВАЛЫ")
    print("=" * 80)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка матрицы признаков
    feat_file = processed_dir / "aapl_features.parquet"
    if not feat_file.exists():
        raise FileNotFoundError(f"Файл {feat_file} не найден! Выполните Спринт 2.")

    features_df = pd.read_parquet(feat_file)
    print(f"✅ Загружена матрица признаков AAPL: {features_df.shape[0]} строк, {features_df.shape[1]} колонок.")

    n_test_windows = 50

    # 2. ML Walk-Forward бэктестинг + Конформные интервалы
    print("\n--- 🤖 Обучение моделей машинного обучения (LightGBM, CatBoost, RF, ElasticNet) ---")
    ml_res_df, ml_leaderboard, fi_dict = run_ml_walk_forward_backtest(
        features_df=features_df,
        ticker="AAPL",
        n_windows=n_test_windows,
    )

    # 3. Deep Learning (GRU) Walk-Forward бэктестинг
    print("\n--- 🧠 Обучение модели глубокого обучения PyTorch (GRU) ---")
    gru_preds, gru_metrics = run_dl_walk_forward_backtest(
        features_df=features_df,
        ticker="AAPL",
        n_windows=n_test_windows,
        seq_len=15,
        epochs=15,
    )

    # Добавляем прогнозы GRU в общий датафрейм результатов
    ml_res_df["GRU_PyTorch"] = gru_preds.values

    # 4. Формирование единого объединенного Leaderboard
    all_models = ["LightGBM", "CatBoost", "RandomForest", "ElasticNet", "GRU_PyTorch", "Naive"]
    full_metrics = {}
    for m in all_models:
        scores = compute_regression_metrics(
            y_true=ml_res_df["Actual_Price"],
            y_pred=ml_res_df[m],
            y_prev=ml_res_df["Current_Price"],
        )
        full_metrics[m] = scores

    unified_leaderboard = build_leaderboard(full_metrics, sort_by="RMSE")

    print("\n" + "=" * 80)
    print(f"📊 ИТОГОВЫЙ LEADERBOARD ML И DL МОДЕЛЕЙ (AAPL, h=1, n_windows={n_test_windows})")
    print("=" * 80)
    print(unified_leaderboard.to_string(index=False))
    print("=" * 80)

    # 5. Сохранение Leaderboard и прогнозов
    lb_csv = reports_dir / "ml_dl_models_leaderboard.csv"
    unified_leaderboard.to_csv(lb_csv, index=False)

    preds_csv = reports_dir / "ml_dl_models_predictions.csv"
    ml_res_df.to_csv(preds_csv, index=False)

    # 6. Визуализации
    print("\n--- 🎨 Генерация графиков в reports/figures/ ---")
    fig_f_path = figures_dir / "07_ml_dl_forecasts_AAPL.png"
    fig_int_path = figures_dir / "09_conformal_intervals_AAPL.png"
    plot_ml_forecasts_and_intervals(
        cv_df=ml_res_df,
        leaderboard_df=unified_leaderboard,
        ticker="AAPL",
        save_forecast_path=fig_f_path,
        save_intervals_path=fig_int_path,
    )
    print(f"  [1/3] График прогнозов ML/DL сохранен: {fig_f_path.name}")
    print(f"  [2/3] График конформных интервалов сохранен: {fig_int_path.name}")

    fig_fi_path = figures_dir / "08_feature_importance.png"
    plot_feature_importance_top(fi_dict=fi_dict, top_n=15, save_path=fig_fi_path)
    print(f"  [3/3] График важности признаков сохранен: {fig_fi_path.name}")

    # Расчет фактического конформного покрытия
    cov_80 = float(np.mean((ml_res_df["Actual_Price"] >= ml_res_df["LGBM_Lower_80"]) &
                           (ml_res_df["Actual_Price"] <= ml_res_df["LGBM_Upper_80"])) * 100.0)
    cov_95 = float(np.mean((ml_res_df["Actual_Price"] >= ml_res_df["LGBM_Lower_95"]) &
                           (ml_res_df["Actual_Price"] <= ml_res_df["LGBM_Upper_95"])) * 100.0)

    # 7. Формирование отчета
    best_model_row = unified_leaderboard.iloc[0].to_dict()
    sprint_3_summary = {
        "status": "COMPLETED",
        "ticker": "AAPL",
        "n_test_windows": n_test_windows,
        "best_model": best_model_row["Model"],
        "best_rmse": best_model_row["RMSE"],
        "best_mae": best_model_row["MAE"],
        "best_da": best_model_row["DA (%)"],
        "conformal_coverage_80": cov_80,
        "conformal_coverage_95": cov_95,
        "leaderboard": unified_leaderboard.to_dict(orient="records"),
        "top_features_lgbm": fi_dict["LightGBM"].head(10).to_dict(),
        "top_features_catboost": fi_dict["CatBoost"].head(10).to_dict(),
        "figures": [fig_f_path.name, fig_fi_path.name, fig_int_path.name],
    }

    summary_file = reports_dir / "sprint_3_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(sprint_3_summary, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Сводка Спринта 3 сохранена в: {summary_file.relative_to(PROJECT_ROOT)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
