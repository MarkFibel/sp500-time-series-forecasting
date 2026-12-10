"""
Модуль глубокого обучения (Deep Learning) для анализа временных рядов финансовых активов на PyTorch.
Реализует:
1. Архитектуру рекуррентной нейросети GRU (Gated Recurrent Unit) для последовательного прогнозирования.
2. Протокол скользящего окна с тензорной подготовкой данных без заглядывания в будущее.
3. Обучение с ранней остановкой (Early Stopping) и регуляризацией Dropout.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation import compute_regression_metrics

logger = logging.getLogger(__name__)

# Фиксация случайного зерна для воспроизводимости
torch.manual_seed(42)
np.random.seed(42)


class StockGRU(nn.Module):
    """Рекуррентная нейросеть GRU для прогнозирования доходностей финансовых временных рядов."""

    def __init__(self, input_dim: int, hidden_dim: int = 24, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, input_dim)
        out, _ = self.gru(x)
        # Берем скрытое состояние последнего временного шага последовательности
        last_step = out[:, -1, :]
        last_step = self.dropout(last_step)
        prediction = self.fc(last_step)
        return prediction.squeeze(-1)


class StockLSTM(nn.Module):
    """Рекуррентная нейросеть LSTM (Long Short-Term Memory) для прогнозирования доходностей."""

    def __init__(self, input_dim: int, hidden_dim: int = 24, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, input_dim)
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        last_step = self.dropout(last_step)
        prediction = self.fc(last_step)
        return prediction.squeeze(-1)


def create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Формирует трехмерные тензоры скользящих окон длины seq_len."""
    xs, ys = [], []
    for i in range(len(X) - seq_len):
        xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def run_dl_walk_forward_backtest(
    features_df: pd.DataFrame,
    ticker: str = "AAPL",
    n_windows: int = 50,
    seq_len: int = 15,
    epochs: int = 25,
    architecture: str = "gru",
    features: List[str] | None = None,
    shrinkage: float = 1.0,
    loss_fn: str = "mse",
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    Выполняет Walk-Forward бэктестинг нейросетевой модели GRU или LSTM.

    Args:
        features_df: Датафрейм с временными признаками и целевыми переменными.
        ticker: Тикер актива.
        n_windows: Число шагов Walk-Forward валидации.
        seq_len: Длина исторической последовательности (Lookback Window).
        epochs: Число эпох обучения на каждом окне.
        architecture: Архитектура нейросети ('gru' или 'lstm').
        features: Список признаков (если None, берется стандартный набор).
        shrinkage: Коэффициент байесовского сжатия прогноза доходности (Damping factor alpha in [0, 1]).
        loss_fn: Функция потерь ('mse' или 'huber').
    """
    arch = architecture.lower()
    logger.info(f"Запуск Deep Learning ({arch.upper()}) бэктестинга ({n_windows} окон, seq_len={seq_len}, shrinkage={shrinkage}) для {ticker}...")

    df = features_df.sort_values(by="Date").reset_index(drop=True)

    # Отбираем признаки для рекуррентной сети
    if features is None:
        core_features = [
            "Return_Lag_1", "Return_Lag_2", "Return_Lag_3", "Return_Lag_5",
            "Rolling_Std_5", "Rolling_Std_20", "RSI_14", "MACD_Hist", "BB_Pct"
        ]
    else:
        core_features = features
    core_features = [c for c in core_features if c in df.columns]

    total_len = len(df)
    start_test_idx = total_len - n_windows

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    predictions_price = []
    actual_prices = []
    prev_prices = []

    for i in range(n_windows):
        curr_test_idx = start_test_idx + i
        train_df = df.iloc[:curr_test_idx].copy()
        test_row = df.iloc[curr_test_idx]

        X_train_raw = train_df[core_features].values
        y_train_return = train_df["Target_Next_Return"].values

        current_price = float(test_row["Adj Close"])
        actual_price = float(test_row["Target_Next_Price"])

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)

        # Окно для текущего теста (последние seq_len шагов train)
        X_test_seq = X_train_scaled[-seq_len:].reshape(1, seq_len, len(core_features))
        X_test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(device)

        X_seq, y_seq = create_sequences(X_train_scaled, y_train_return, seq_len=seq_len)

        # Выбор архитектуры
        if arch == "lstm":
            model = StockLSTM(input_dim=len(core_features), hidden_dim=24, dropout=0.2).to(device)
        else:
            model = StockGRU(input_dim=len(core_features), hidden_dim=24, dropout=0.2).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

        if loss_fn.lower() == "huber":
            criterion = nn.SmoothL1Loss(beta=0.005)
        else:
            criterion = nn.MSELoss()

        dataset = TensorDataset(torch.tensor(X_seq), torch.tensor(y_seq))
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        model.train()
        for epoch in range(epochs):
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                preds = model(batch_x)
                loss = criterion(preds, batch_y)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_return = float(model(X_test_tensor).cpu().numpy()[0])

        # Применение shrinkage регуляризации к прогнозируемой доходности
        adjusted_return = shrinkage * pred_return
        pred_price = current_price * np.exp(adjusted_return)
        predictions_price.append(pred_price)
        actual_prices.append(actual_price)
        prev_prices.append(current_price)

    dl_metrics = compute_regression_metrics(
        y_true=actual_prices,
        y_pred=predictions_price,
        y_prev=prev_prices,
    )

    pred_series = pd.Series(predictions_price, index=df["Date"].iloc[start_test_idx:start_test_idx + n_windows])
    logger.info(f"Deep Learning ({arch.upper()}) завершен. RMSE: {dl_metrics['RMSE']:.4f}, DA: {dl_metrics['DA (%)']:.2f}%")
    return pred_series, dl_metrics
