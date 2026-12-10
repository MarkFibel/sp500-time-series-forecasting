"""
Модуль инженерии признаков (Feature Engineering) для временных рядов финансовых активов.
Реализует:
1. Авторегрессионные лаговые признаки (Lags).
2. Скользящие оконные агрегаты (Rolling Mean, Std/Волатильность, Min, Max).
3. Технические индикаторы: RSI, MACD, Bollinger Bands, ATR, OBV.
4. Календарные и циклические тригонометрические признаки.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Рассчитывает индекс относительной силы (RSI)."""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    # Экспоненциальное скользящее среднее (Wilder's smoothing)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False).mean()
    
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def compute_macd(
    prices: pd.Series,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Рассчитывает MACD, сигнальную линию и гистограмму схождения/расхождения."""
    ema_fast = prices.ewm(span=fast_period, adjust=False).mean()
    ema_slow = prices.ewm(span=slow_period, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    prices: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Рассчитывает Полосы Боллинджера: среднюю, верхнюю, нижнюю полосы, ширину канала и %B."""
    sma = prices.rolling(window=window).mean()
    rstd = prices.rolling(window=window).std()
    upper = sma + num_std * rstd
    lower = sma - num_std * rstd
    bandwidth = (upper - lower) / sma.replace(0, np.nan)
    percent_b = (prices - lower) / (upper - lower).replace(0, np.nan)
    return sma, upper, lower, bandwidth, percent_b


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Рассчитывает средний истинный диапазон (Average True Range, ATR)."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=window).mean()
    return atr


def compute_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Рассчитывает балансовый объём (On-Balance Volume, OBV)."""
    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * volume).cumsum()
    return obv


def generate_time_series_features(
    df: pd.DataFrame,
    price_col: str = "Adj Close",
    return_col: str = "Log_Return",
    lags: Sequence[int] = (1, 2, 3, 5, 10, 20),
    rolling_windows: Sequence[int] = (5, 10, 20, 60),
) -> pd.DataFrame:
    """
    Генерирует полный набор признаков для временного ряда одного актива.

    Args:
        df: DataFrame с колонками ['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Log_Return'].
        price_col: Название колонки цены.
        return_col: Название колонки доходности.
        lags: Список лагов для генерации авторегрессионных признаков.
        rolling_windows: Размеры скользящих окон.

    Returns:
        pd.DataFrame с добавленными признаками, отсортированный по дате, без пропусков (dropna).
    """
    res = df.copy()
    res["Date"] = pd.to_datetime(res["Date"])
    res = res.sort_values(by="Date").reset_index(drop=True)

    prices = res[price_col]
    returns = res[return_col] if return_col in res.columns else np.log(prices / prices.shift(1))

    # 1. Авторегрессионные лаги доходностей и цен
    for lag in lags:
        res[f"Return_Lag_{lag}"] = returns.shift(lag)
        res[f"Price_Lag_{lag}"] = prices.shift(lag)

    # 2. Скользящие оконные статистики доходностей (Rolling Features)
    for w in rolling_windows:
        res[f"Rolling_Mean_{w}"] = returns.rolling(window=w).mean()
        res[f"Rolling_Std_{w}"] = returns.rolling(window=w).std()
        res[f"Rolling_Min_{w}"] = returns.rolling(window=w).min()
        res[f"Rolling_Max_{w}"] = returns.rolling(window=w).max()
        res[f"Rolling_Skew_{w}"] = returns.rolling(window=w).skew()
        # Отношение текущей цены к скользящему среднему цен
        res[f"Price_to_SMA_{w}"] = prices / prices.rolling(window=w).mean()

    # 3. Технические индикаторы
    res["RSI_14"] = compute_rsi(prices, window=14)
    macd_line, macd_signal, macd_hist = compute_macd(prices, 12, 26, 9)
    res["MACD_Line"] = macd_line
    res["MACD_Signal"] = macd_signal
    res["MACD_Hist"] = macd_hist

    bb_sma, bb_up, bb_low, bb_w, bb_pct = compute_bollinger_bands(prices, 20, 2.0)
    res["BB_Upper"] = bb_up
    res["BB_Lower"] = bb_low
    res["BB_Width"] = bb_w
    res["BB_Pct"] = bb_pct

    if all(col in res.columns for col in ["High", "Low"]):
        res["ATR_14"] = compute_atr(res["High"], res["Low"], prices, window=14)

    if "Volume" in res.columns:
        res["OBV"] = compute_obv(prices, res["Volume"])
        res["Volume_SMA_20"] = res["Volume"].rolling(window=20).mean()
        res["Volume_Ratio_20"] = res["Volume"] / res["Volume_SMA_20"].replace(0, np.nan)

    # 4. Календарные и циклические признаки
    dt = res["Date"].dt
    res["DayOfWeek"] = dt.dayofweek
    res["DayOfMonth"] = dt.day
    res["Month"] = dt.month
    res["Quarter"] = dt.quarter

    # Синус-косинус кодирование дня недели (0-4 для торговых дней) и месяца (1-12)
    res["Sin_DayOfWeek"] = np.sin(2 * np.pi * res["DayOfWeek"] / 5.0)
    res["Cos_DayOfWeek"] = np.cos(2 * np.pi * res["DayOfWeek"] / 5.0)
    res["Sin_Month"] = np.sin(2 * np.pi * res["Month"] / 12.0)
    res["Cos_Month"] = np.cos(2 * np.pi * res["Month"] / 12.0)

    # 5. Целевые переменные на шаг вперед (Target t+1)
    res["Target_Next_Return"] = returns.shift(-1)
    res["Target_Next_Price"] = prices.shift(-1)
    res["Target_Next_Direction"] = (res["Target_Next_Return"] > 0).astype(int)

    # Удаляем краевые NaN из-за максимального окна и лагов
    clean_features_df = res.dropna().reset_index(drop=True)
    logger.info(f"Сформирована матрица признаков: {clean_features_df.shape[0]} наблюдений, {clean_features_df.shape[1]} признаков.")
    return clean_features_df
