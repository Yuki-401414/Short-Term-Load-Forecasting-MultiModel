"""回归评价指标模块。

这里放短期负荷预测常用的 MAE、RMSE、MAPE，方便不同模型复用。
"""

import numpy as np


def mae(y_true, y_pred) -> float:
    """计算平均绝对误差 MAE。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """计算均方根误差 RMSE。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true, y_pred) -> float:
    """计算平均绝对百分比误差 MAPE。

    为避免真实值为 0 时除零，这里会跳过 y_true 为 0 的位置。
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    non_zero_mask = y_true != 0

    if not np.any(non_zero_mask):
        return float("nan")

    return float(np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100)


def evaluate_regression(y_true, y_pred) -> dict[str, float]:
    """一次性计算多个回归指标。"""
    return {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
    }
