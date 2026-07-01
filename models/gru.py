"""GRU model for short-term load forecasting."""

import torch
from torch import nn


class GRUForecaster(nn.Module):
    """使用 GRU 进行单步负荷预测。

    输入形状：[batch_size, lookback, feature_dim]
    输出形状：[batch_size]
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """取最后一个时间步的隐藏状态进行预测。"""
        output, _ = self.gru(x)
        last_hidden = output[:, -1, :]
        prediction = self.fc(last_hidden)
        return prediction.squeeze(-1)
