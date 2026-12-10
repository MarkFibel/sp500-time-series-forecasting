"""
Скрипт выполнения Спринта 2:
1. Инженерия признаков (лаги, скользящие агрегаты, RSI, MACD, Bollinger Bands, ATR, OBV, календарные циклы)
2. Сохранение матрицы признаков в data/processed/
3. Walk-Forward бэктестинг пула статистических моделей (Naive, WindowAverage, RWD, AutoARIMA, AutoETS, AutoTheta, ARIMA(2,1,2))
4. Расчет метрик (MAE, RMSE, MAPE, sMAPE, R2, Directional Accuracy)
5. Построение графиков прогнозов и сохранение отчета в reports/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.features import generate_time_series_features
from src.stats_models import plot_statistical_forecast_results, run_statistical_backtest


def main():
    print("=" * 75)
    print("🚀 ЗАПУСК СПРИНТА 2: ИНЖЕНЕРИЯ ПРИЗНАКОВ И СТАТИСТИЧЕСКОЕ МОДЕЛИРОВАНИЕ")
    print("=" * 75)

    processed_dir = PROJECT_ROOT / "data" / "processed"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка очищенного датасета целевого актива (AAPL)
    aapl_file = processed_dir / "aapl_processed.parquet"
    if not aapl_file.exists():
        raise FileNotFoundError(f"Файл {aapl_file} не найден! Сначала выполните Спринт 1.")

    df_aapl = pd.read_parquet(aapl_file)
    print(f"✅ Загружен очищенный датасет AAPL: {len(df_aapl)} записей.")

    # 2. Инженерия признаков
    print("\n--- 🛠 Генерация признаков (Lags, Rolling stats, RSI, MACD, Bollinger Bands) ---")
    features_df = generate_time_series_features(
        df_aapl,
        price_col="Adj Close",
        return_col="Log_Return",
        lags=(1, 2, 3, 5, 10, 20),
        rolling_windows=(5, 10, 20, 60),
    )
    
    # Сохраняем матрицу признаков
    features_parquet = processed_dir / "aapl_features.parquet"
    features_csv = processed_dir / "aapl_features.csv"
    features_df.to_parquet(features_parquet, index=False)
    features_df.to_csv(features_csv, index=False)
    print(f"✅ Матрица признаков сохранена: {features_df.shape[0]} строк, {features_df.shape[1]} колонок.")
    print(f"   Файлы: {features_parquet.name}, {features_csv.name}")

    # 3. Walk-Forward бэктестинг статистических моделей
    print("\n--- 📈 Walk-Forward бэктестинг статистических моделей (Rolling Origin) ---")
    n_test_windows = 50
    cv_res, leaderboard = run_statistical_backtest(
        df=df_aapl,
        ticker="AAPL",
        target_col="Adj Close",
        n_windows=n_test_windows,
        h=1,
    )

    print("\n" + "=" * 75)
    print(f"📊 СВОДНЫЙ LEADERBOARD СТАТИСТИЧЕСКИХ МОДЕЛЕЙ (AAPL, h=1, n_windows={n_test_windows})")
    print("=" * 75)
    print(leaderboard.to_string(index=False))
    print("=" * 75)

    # 4. Сохранение результатов и Leaderboard
    lb_csv = reports_dir / "statistical_models_leaderboard.csv"
    leaderboard.to_csv(lb_csv, index=False)
    
    cv_csv = reports_dir / "statistical_models_predictions.csv"
    cv_res.to_csv(cv_csv, index=False)

    # 5. Визуализация прогнозов
    fig_path = figures_dir / "06_statistical_forecasts_AAPL.png"
    plot_statistical_forecast_results(
        cv_df=cv_res,
        leaderboard_df=leaderboard,
        ticker="AAPL",
        save_path=fig_path,
    )
    print(f"\n🎨 График сопоставления прогнозов сохранен в: {fig_path.relative_to(PROJECT_ROOT)}")

    # 6. Формирование итогового отчета по Спринту 2
    best_row = leaderboard.iloc[0].to_dict()
    sprint_2_summary = {
        "status": "COMPLETED",
        "ticker": "AAPL",
        "n_test_windows": n_test_windows,
        "features_shape": list(features_df.shape),
        "best_model": best_row["Model"],
        "best_rmse": best_row["RMSE"],
        "best_mae": best_row["MAE"],
        "best_da": best_row["DA (%)"],
        "leaderboard": leaderboard.to_dict(orient="records"),
        "figure": str(fig_path.name),
    }

    summary_path = reports_dir / "sprint_2_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(sprint_2_summary, f, indent=2, ensure_ascii=False)
    print(f"✅ Сводка Спринта 2 сохранена в: {summary_path.relative_to(PROJECT_ROOT)}")
    print("=" * 75)


if __name__ == "__main__":
    main()
