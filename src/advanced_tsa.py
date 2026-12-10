"""
Модуль передовых методов анализа временных рядов (Cutting-Edge TSA):
1. Вейвлет-фильтрация (Wavelet Multiresolution Analysis via PyWavelets):
   - Разложение дискретным вейвлет-преобразованием (DWT, вейвлет Добеши db4)
   - Универсальное мягкое пороговое сглаживание Донохо-Джонстона: lambda = sigma * sqrt(2 * ln(N))
   - Извлечение низкочастотного тренда и высокочастотного микроструктурного шума
2. Детекция смены рыночных режимов (Market Regime Change Point Detection via ruptures):
   - Алгоритм PELT (Pruned Exact Linear Time) с RBF-ядром на многомерном векторе [Цена, Волатильность]
   - Сегментация временного ряда на структурные рыночные эпохи
3. Обучение вейвлет-усиленной модели Wavelet-LightGBM
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import ruptures as rpt
from sklearn.preprocessing import StandardScaler

from src.evaluation import compute_regression_metrics
from src.ml_models import prepare_feature_columns

logger = logging.getLogger(__name__)


def apply_wavelet_denoising(
    series: pd.Series | np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    mode: str = "soft",
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """
    Выполняет мультирезолюционную вейвлет-декомпозицию и фильтрацию микроструктурного шума.
    Использует адаптивный порог Донохо-Джонстона (Universal Thresholding).

    Returns:
        (denoised_signal, noise_component, list_of_raw_coefficients)
    """
    signal = np.array(series, copy=True, dtype=np.float64)
    n = len(signal)

    # 1. Многоуровневое вейвлет-разложение
    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level)

    # 2. Оценка дисперсии шума по первому детальному уровню cD_1 (высокие частоты)
    sigma = float(np.median(np.abs(coeffs[-1])) / 0.6745)
    threshold = float(sigma * np.sqrt(2.0 * np.log(n)))

    # 3. Мягкое пороговое сглаживание для детальных коэффициентов (аппроксимация cA_J не модифицируется)
    new_coeffs = [coeffs[0]]
    for detail_level in coeffs[1:]:
        new_coeffs.append(pywt.threshold(detail_level, threshold, mode=mode))

    # 4. Обратное вейвлет-преобразование (IDWT)
    denoised_signal = pywt.waverec(new_coeffs, wavelet=wavelet)[:n]
    noise_component = signal - denoised_signal

    return denoised_signal, noise_component, coeffs


def detect_market_regimes_pelt(
    df: pd.DataFrame,
    features: Sequence[str] = ("Adj Close", "Volatility_20"),
    min_size: int = 60,
    penalty: float = 10.0,
) -> Tuple[List[int], List[str], np.ndarray]:
    """
    Выявляет точки структурных сдвигов рыночного режима (Change Points)
    с помощью алгоритма PELT с ядром радиального базиса (RBF Kernel).

    Returns:
        (breakpoints_indices, breakpoint_dates, normalized_signal)
    """
    sub_df = df.dropna(subset=list(features)).copy().sort_values(by="Date").reset_index(drop=True)
    raw_signal = sub_df[list(features)].values.astype(np.float64)

    # Нормализация для сбалансированного ядра
    mean_vec = np.mean(raw_signal, axis=0)
    std_vec = np.std(raw_signal, axis=0) + 1e-8
    norm_signal = (raw_signal - mean_vec) / std_vec

    algo = rpt.Pelt(model="rbf", min_size=min_size).fit(norm_signal)
    bkps = algo.predict(pen=penalty)

    # Даты точек перелома
    bkp_dates = []
    for idx in bkps[:-1]:
        if idx < len(sub_df):
            bkp_dates.append(str(sub_df["Date"].iloc[idx].date()))

    logger.info(f"Обнаружено {len(bkp_dates)} точек смены рыночных режимов: {bkp_dates}")
    return bkps, bkp_dates, norm_signal


def run_wavelet_lightgbm_backtest(
    features_df: pd.DataFrame,
    n_windows: int = 46,
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    Запускает Walk-Forward бэктестинг для модели Wavelet-LightGBM,
    обученной на признаках, обогащенных вейвлет-разложением.
    """
    df = features_df.copy().sort_values(by="Date").reset_index(drop=True)

    # Генерируем вейвлет-признаки
    prices = np.array(df["Adj Close"].values, copy=True, dtype=np.float64)
    denoised_p, noise_p, _ = apply_wavelet_denoising(prices, wavelet="db4", level=3)

    df["Wavelet_Price"] = denoised_p
    df["Wavelet_Noise"] = noise_p
    df["Wavelet_Return"] = np.log(df["Wavelet_Price"] / df["Wavelet_Price"].shift(1)).fillna(0.0)
    df["Wavelet_Ratio"] = prices / np.where(denoised_p == 0, 1.0, denoised_p)

    feature_cols = prepare_feature_columns(df)

    start_idx = len(df) - n_windows
    preds_price = []
    actuals = []
    prevs = []

    for i in range(n_windows):
        curr_idx = start_idx + i
        train_df = df.iloc[:curr_idx]
        test_row = df.iloc[curr_idx]

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[feature_cols].values)
        y_train = train_df["Target_Next_Return"].values

        X_test = scaler.transform(test_row[feature_cols].values.reshape(1, -1))

        # Модель градиентного бустинга с регуляризацией
        model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        pred_ret = float(model.predict(X_test)[0])
        curr_price = float(test_row["Adj Close"])
        pred_p = curr_price * np.exp(pred_ret)

        preds_price.append(pred_p)
        actuals.append(float(test_row["Target_Next_Price"]))
        prevs.append(curr_price)

    metrics = compute_regression_metrics(actuals, preds_price, prevs)
    pred_series = pd.Series(preds_price, index=df["Date"].iloc[start_idx : start_idx + n_windows])
    logger.info(f"Wavelet-LightGBM завершен. RMSE: {metrics['RMSE']:.4f}, DA: {metrics['DA (%)']:.2f}%")
    return pred_series, metrics


def plot_wavelet_analysis(
    dates: pd.Series,
    original: np.ndarray,
    denoised: np.ndarray,
    noise: np.ndarray,
    ticker: str = "AAPL",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Визуализирует мультирезолюционную вейвлет-фильтрацию сигнала."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True, gridspec_kw={"height_ratios": [2.5, 1.2]})

    ax1.plot(dates, original, color="#7f7f7f", alpha=0.6, lw=1.2, label=f"Исходный ряд {ticker}")
    ax1.plot(dates, denoised, color="#1f77b4", lw=2.0, label="Вейвлет-тренд (DWT db4, Soft Universal Threshold)")
    ax1.set_title(f"Мультирезолюционная вейвлет-фильтрация (Wavelet Denoising) для {ticker}", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Цена (USD)", fontsize=10)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2.plot(dates, noise, color="#d62728", lw=0.9, alpha=0.8, label="Высокочастотный шум микроструктуры")
    ax2.axhline(0, color="black", lw=0.8, ls="--")
    ax2.set_title("Отфильтрованный компонент рыночного шума", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Шум (USD)", fontsize=10)
    ax2.set_xlabel("Дата", fontsize=10)
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_market_regimes(
    df: pd.DataFrame,
    bkps: List[int],
    dates: List[str],
    ticker: str = "AAPL",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Визуализирует выявленные структурные сдвиги рыночных режимов алгоритмом ruptures PELT."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    dt = pd.to_datetime(df["Date"])
    prices = df["Adj Close"]
    vol = df["Volatility_20"]

    # Палитра цветов для рыночных эпох
    regime_colors = ["#e8f4f8", "#fff2e6", "#eafaf1", "#fbeee6", "#f4ecf7", "#e8f8f5", "#fef9e7", "#ebf5fb", "#fdedec", "#e8edf3", "#fcf3cf"]

    # 1. График цен с зонами режимов
    ax1.plot(dt, prices, color="#1f77b4", lw=1.8, label=f"Цена {ticker}")
    start_i = 0
    for reg_idx, b_idx in enumerate(bkps):
        end_i = min(b_idx, len(df) - 1)
        color = regime_colors[reg_idx % len(regime_colors)]
        ax1.axvspan(dt.iloc[start_i], dt.iloc[end_i], color=color, alpha=0.5, label=f"Режим {reg_idx+1}" if reg_idx < 4 else "")
        if b_idx < len(df):
            ax1.axvline(dt.iloc[b_idx], color="#d62728", lw=1.5, ls="--")
        start_i = end_i

    ax1.set_title(f"Структурная детекция смены рыночных режимов (ruptures PELT / RBF Kernel) для {ticker}", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Цена (USD)", fontsize=10)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # 2. График волатильности
    ax2.plot(dt, vol * 100, color="#ff7f0e", lw=1.4, label="Реализованная волатильность (20 дней, % годовых)")
    for b_idx in bkps[:-1]:
        if b_idx < len(df):
            ax2.axvline(dt.iloc[b_idx], color="#d62728", lw=1.5, ls="--")
    ax2.set_title("Динамика волатильности на границах структурных сдвигов", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Волатильность (%)", fontsize=10)
    ax2.set_xlabel("Дата", fontsize=10)
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig
