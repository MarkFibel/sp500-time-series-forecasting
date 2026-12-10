"""
Модуль загрузки, валидации и первичной предобработки финансовых временных рядов.
Поддерживает выгрузку котировок через yfinance, контроль пропусков,
календарную синхронизацию (NYSE Business Days) и расчет базовых финансовых доходностей.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_or_fetch_sp500_data(
    tickers: Sequence[str] = ("AAPL", "MSFT", "AMZN", "GOOGL"),
    raw_dir: str | Path = "data/raw",
    include_synthetic_index: bool = True,
    start_date: str = "2018-01-01",
    end_date: str = "2026-11-20",
    save_raw_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Загружает котировки акций S&P 500 из локального датасета Kaggle (all_stocks_5yr.csv)
    или выгружает через yfinance при необходимости.
    
    Также опционально строит агрегированный индекс 'SP500_INDEX' как равновесный
    индекс рынка на основе топ-активов S&P 500.
    """
    effective_raw_dir = Path(save_raw_dir) if save_raw_dir else Path(raw_dir)
    kaggle_csv = effective_raw_dir / "all_stocks_5yr.csv"
    
    if kaggle_csv.exists():
        logger.info(f"Загрузка данных из локального Kaggle датасета: {kaggle_csv}")
        df_raw = pd.read_csv(kaggle_csv)
        df_raw["Date"] = pd.to_datetime(df_raw["date"])
        df_raw = df_raw.rename(columns={
            "Name": "Ticker",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume"
        })
        df_raw["Adj Close"] = df_raw["Close"]
        
        # Фильтруем запрашиваемые тикеры
        available_tickers = df_raw["Ticker"].unique().tolist()
        selected_tickers = [t for t in tickers if t in available_tickers]
        filtered_df = df_raw[df_raw["Ticker"].isin(selected_tickers)].copy()
        
        # Опционально создаем агрегированный индекс SP500_INDEX
        if include_synthetic_index:
            logger.info("Формирование равновесного бенчмарка 'SP500_INDEX' на основе корзины акций...")
            idx_df = (
                df_raw.groupby("Date")[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
                .mean()
                .reset_index()
            )
            idx_df["Ticker"] = "SP500_INDEX"
            filtered_df = pd.concat([filtered_df, idx_df], ignore_index=True)
            
        filtered_df = filtered_df.sort_values(by=["Ticker", "Date"]).reset_index(drop=True)
        return filtered_df
    
    # Резервный путь: загрузка через yfinance
    logger.info("Локальный датасет не найден, попытка загрузки через yfinance...")
    raw_data = yf.download(
        tickers=list(tickers),
        group_by="ticker",
        auto_adjust=False,
        threads=True,
    )
    records = []
    for ticker in tickers:
        if ticker in raw_data.columns.levels[0]:
            df_sub = raw_data[ticker].dropna(how="all").copy().reset_index()
            date_col = "Date" if "Date" in df_sub.columns else df_sub.columns[0]
            df_sub["Ticker"] = ticker
            df_sub = df_sub.rename(columns={date_col: "Date"})
            records.append(df_sub)
    combined_df = pd.concat(records, ignore_index=True)
    combined_df["Date"] = pd.to_datetime(combined_df["Date"]).dt.tz_localize(None)
    return combined_df.sort_values(by=["Ticker", "Date"]).reset_index(drop=True)


# Алиас для обратной совместимости
fetch_financial_data = load_or_fetch_sp500_data


def preprocess_ticker_series(
    df: pd.DataFrame,
    ticker: str = "SPY",
    price_col: str = "Adj Close",
    freq: str = "B",
) -> pd.DataFrame:
    """
    Предобрабатывает временной ряд одного актива:
    - Контролирует монотонность дат и отсутствие дубликатов.
    - Приводит к бизнес-календарю (freq='B' для NYSE Trading Days).
    - Заполняет неторговые окна forward fill (сохраняя ценовую непрерывность).
    - Рассчитывает процентные и логарифмические доходности.
    - Рассчитывает скользящие средние (SMA20, SMA50, SMA200) и реализованную волатильность.

    Args:
        df: DataFrame с колонками [Date, Ticker, Open, High, Low, Close, Adj Close, Volume].
        ticker: Выбранный тикер.
        price_col: Целевая колонка цены (по умолчанию 'Adj Close').
        freq: Частота календарной сетки ('B' - business days).

    Returns:
        pd.DataFrame с расширенным набором аналитических колонок.
    """
    ticker_df = df[df["Ticker"] == ticker].copy()
    if ticker_df.empty:
        raise ValueError(f"Тикер '{ticker}' не найден во входном DataFrame!")

    ticker_df = ticker_df.sort_values(by="Date").drop_duplicates(subset=["Date"]).set_index("Date")

    # Реиндексация по регулярному бизнес-календарю
    full_idx = pd.date_range(start=ticker_df.index.min(), end=ticker_df.index.max(), freq=freq)
    ticker_df = ticker_df.reindex(full_idx)
    ticker_df["Ticker"] = ticker

    # Forward fill цен (для дней праздников, когда биржа закрыта)
    price_columns = [col for col in ["Open", "High", "Low", "Close", "Adj Close"] if col in ticker_df.columns]
    ticker_df[price_columns] = ticker_df[price_columns].ffill().bfill()
    
    if "Volume" in ticker_df.columns:
        ticker_df["Volume"] = ticker_df["Volume"].fillna(0.0)

    # Расчет доходностей
    p = ticker_df[price_col]
    ticker_df["Return"] = p.pct_change()
    ticker_df["Log_Return"] = np.log(p / p.shift(1))

    # Скользящие средние
    ticker_df["SMA_20"] = p.rolling(window=20).mean()
    ticker_df["SMA_50"] = p.rolling(window=50).mean()
    ticker_df["SMA_200"] = p.rolling(window=200).mean()

    # Реализованная волатильность за 20 торговых дней (аннуализированная: * sqrt(252))
    ticker_df["Volatility_20"] = ticker_df["Log_Return"].rolling(window=20).std() * np.sqrt(252)

    # Направление изменения (1 - рост, 0 - падение/без изменений)
    ticker_df["Direction"] = (ticker_df["Log_Return"] > 0).astype(int)

    ticker_df = ticker_df.reset_index().rename(columns={"index": "Date"})
    
    # Удаляем первую строку с NaN из-за shift
    cleaned_df = ticker_df.dropna(subset=["Log_Return"]).reset_index(drop=True)
    
    logger.info(f"Предобработка завершена для тикера {ticker}. Строк: {len(cleaned_df)}, колонок: {cleaned_df.shape[1]}")
    return cleaned_df


def save_processed_dataset(df: pd.DataFrame, output_dir: str | Path, filename_prefix: str = "sp500") -> dict[str, Path]:
    """Сохраняет очищенный датасет в форматах CSV и Parquet."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    
    csv_file = out / f"{filename_prefix}_processed.csv"
    parquet_file = out / f"{filename_prefix}_processed.parquet"
    
    df.to_csv(csv_file, index=False)
    df.to_parquet(parquet_file, index=False)
    logger.info(f"Обработанные данные сохранены в {csv_file} и {parquet_file}")
    
    return {"csv": csv_file, "parquet": parquet_file}
