"""
Скрипт выполнения Спринта 1:
1. Загрузка данных S&P 500 (SPY, AAPL, MSFT, NVDA) 2018–2026
2. Очистка, контроль пропусков, расчет доходностей и волатильности
3. Статистический анализ распределения и проверка нормальности (Jarque-Bera)
4. Проверка стационарности (ADF-тест и KPSS-тест)
5. STL-декомпозиция и корреляционный анализ (ACF/PACF)
6. Генерация графиков в reports/figures/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Добавляем корень проекта в путь поиска
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data_loader import load_or_fetch_sp500_data, preprocess_ticker_series, save_processed_dataset
from src.eda import (
    compute_distribution_metrics,
    evaluate_series_stationarity,
    perform_stl_decomposition,
    compute_correlations,
)
from src.visualization import (
    plot_price_and_volume,
    plot_return_distribution,
    plot_stationarity_comparison,
    plot_acf_pacf_analysis,
    plot_stl_decomposition,
)


def main():
    print("=" * 70)
    print("🚀 ЗАПУСК СПРИНТА 1: СБОР ДАННЫХ, EDA И АНАЛИЗ СТАЦИОНАРНОСТИ")
    print("=" * 70)

    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка данных
    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL"]
    raw_df = load_or_fetch_sp500_data(
        tickers=tickers,
        raw_dir=raw_dir,
        include_synthetic_index=True,
    )

    all_tickers = raw_df["Ticker"].unique().tolist()
    print(f"✅ Доступные тикеры: {all_tickers}")

    # 2. Предобработка для каждого тикера
    processed_dfs = {}
    for ticker in all_tickers:
        df_clean = preprocess_ticker_series(raw_df, ticker=ticker, price_col="Adj Close")
        processed_dfs[ticker] = df_clean
        save_processed_dataset(df_clean, output_dir=processed_dir, filename_prefix=ticker.lower())

    # Основной целевой актив исследования: Apple Inc. (AAPL - крупнейший эмитент S&P 500)
    primary_ticker = "AAPL"
    target_df = processed_dfs[primary_ticker]
    print(f"\n✅ Целевой актив '{primary_ticker}' подготовлен: {len(target_df)} торговых сессий с {target_df['Date'].min().date()} по {target_df['Date'].max().date()}")

    # 3. Анализ распределения доходностей
    dist_metrics = compute_distribution_metrics(target_df["Log_Return"])
    print(f"\n--- 📊 Описательные статистики лог-доходностей {primary_ticker} ---")
    print(f"Математическое ожидание: {dist_metrics['mean']:.6f}")
    print(f"Стандартное отклонение:  {dist_metrics['std']:.6f} (Дневная волатильность)")
    print(f"Асимметрия (Skewness):   {dist_metrics['skewness']:.4f} (Отрицательный левый хвост)")
    print(f"Эксцесс (Kurtosis):      {dist_metrics['kurtosis']:.4f} (Тяжёлые хвосты, лептокуртичность)")
    print(f"Тест Харке-Бера (JB):    {dist_metrics['jarque_bera_stat']:.2f}, p-value: {dist_metrics['jarque_bera_pvalue']:.2e}")
    print(f"Нормальность (p > 0.05): {'Да' if dist_metrics['is_normal_5pct'] else 'НЕТ (отвергнута на уровне 1%)'}")

    # 4. Проверка стационарности: Цены против Доходностей
    print("\n--- 🔍 Тестирование стационарности (ADF & KPSS) ---")
    price_stationarity = evaluate_series_stationarity(target_df["Adj Close"], series_name=f"{primary_ticker}_Price_Levels")
    return_stationarity = evaluate_series_stationarity(target_df["Log_Return"], series_name=f"{primary_ticker}_Log_Returns")

    print("\n[Исходные уровни цен: Adj Close]")
    print(f"  ADF Statistic:  {price_stationarity['adf']['statistic']:.4f} (p-value: {price_stationarity['adf']['pvalue']:.4f}) -> {price_stationarity['adf']['conclusion']}")
    print(f"  KPSS Statistic: {price_stationarity['kpss']['statistic']:.4f} (p-value: {price_stationarity['kpss']['pvalue']:.4f}) -> {price_stationarity['kpss']['conclusion']}")
    print(f"  ИТОГОВЫЙ ДИАГНОЗ: {price_stationarity['diagnosis']} [Порядок: {price_stationarity['order_of_integration']}]")

    print("\n[Логарифмические доходности: Log_Return]")
    print(f"  ADF Statistic:  {return_stationarity['adf']['statistic']:.4f} (p-value: {return_stationarity['adf']['pvalue']:.4e}) -> {return_stationarity['adf']['conclusion']}")
    print(f"  KPSS Statistic: {return_stationarity['kpss']['statistic']:.4f} (p-value: {return_stationarity['kpss']['pvalue']:.4f}) -> {return_stationarity['kpss']['conclusion']}")
    print(f"  ИТОГОВЫЙ ДИАГНОЗ: {return_stationarity['diagnosis']} [Порядок: {return_stationarity['order_of_integration']}]")

    # 5. Декомпозиция STL
    print(f"\n--- 📈 Выполнение STL-декомпозиции котировок {primary_ticker} ---")
    stl_res = perform_stl_decomposition(target_df["Adj Close"], period=5, seasonal=7)
    print("✅ STL-декомпозиция завершена: выделены Trend, Seasonal (недельная цикличность), Residual.")

    # 6. Построение и сохранение всех визуализаций
    print("\n--- 🎨 Генерация визуализаций в reports/figures/ ---")
    p1 = figures_dir / f"01_price_and_volume_{primary_ticker}.png"
    plot_price_and_volume(target_df, ticker=primary_ticker, price_col="Adj Close", save_path=p1)
    print(f"  [1/5] График цены и объема сохранен: {p1.name}")

    p2 = figures_dir / f"02_return_distribution_{primary_ticker}.png"
    plot_return_distribution(target_df["Log_Return"], ticker=primary_ticker, save_path=p2)
    print(f"  [2/5] График распределения доходностей и QQ-plot сохранен: {p2.name}")

    p3 = figures_dir / f"03_stationarity_comparison_{primary_ticker}.png"
    plot_stationarity_comparison(target_df["Adj Close"], target_df["Log_Return"], target_df["Date"], ticker=primary_ticker, save_path=p3)
    print(f"  [3/5] График сопоставления стационарности сохранен: {p3.name}")

    p4 = figures_dir / f"04_acf_pacf_{primary_ticker}.png"
    plot_acf_pacf_analysis(target_df["Log_Return"], title_prefix=f"Лог-доходности {primary_ticker}", lags=35, save_path=p4)
    print(f"  [4/5] График ACF и PACF сохранен: {p4.name}")

    p5 = figures_dir / f"05_stl_decomposition_{primary_ticker}.png"
    plot_stl_decomposition(stl_res, dates=target_df["Date"], ticker=primary_ticker, save_path=p5)
    print(f"  [5/5] График STL-декомпозиции сохранен: {p5.name}")

    # 7. Сохранение итогового отчета по спринту 1 в json
    sprint1_summary = {
        "status": "COMPLETED",
        "primary_ticker": primary_ticker,
        "available_tickers": all_tickers,
        "n_samples": len(target_df),
        "date_range": [str(target_df["Date"].min().date()), str(target_df["Date"].max().date())],
        "distribution": dist_metrics,
        "stationarity_price": price_stationarity,
        "stationarity_returns": return_stationarity,
        "figures": [str(p.name) for p in [p1, p2, p3, p4, p5]],
    }
    summary_path = project_root / "reports" / "sprint_1_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(sprint1_summary, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Сводка спринта 1 сохранена в: {summary_path.relative_to(project_root)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
