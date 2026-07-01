"""Data visualization module.

当前阶段只做探索性可视化，不进行数据清洗、特征工程或模型训练。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def _prepare_save_path(save_path: str | Path) -> Path:
    """确保图片保存目录存在。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    return save_path


def _get_plot_data(df: pd.DataFrame, time_col: str, load_col: str) -> pd.DataFrame:
    """准备绘图数据，只转换类型，不做额外清洗。"""
    plot_data = df[[time_col, load_col]].copy()
    plot_data[time_col] = pd.to_datetime(plot_data[time_col], errors="coerce")
    plot_data[load_col] = pd.to_numeric(plot_data[load_col], errors="coerce")
    return plot_data.dropna(subset=[time_col, load_col])


def plot_load_time_series(df: pd.DataFrame, time_col: str, load_col: str, save_path: str | Path) -> None:
    """绘制负荷随时间变化曲线，用于观察整体趋势和异常波动。"""
    save_path = _prepare_save_path(save_path)
    plot_data = _get_plot_data(df, time_col, load_col)

    plt.figure(figsize=(14, 5))
    plt.plot(plot_data[time_col], plot_data[load_col], linewidth=0.8)
    plt.title("Load Time Series")
    plt.xlabel("Time")
    plt.ylabel("Load")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_hourly_average_load(df: pd.DataFrame, time_col: str, load_col: str, save_path: str | Path) -> None:
    """绘制一天 24 小时的平均负荷，用于观察日内用电规律。"""
    save_path = _prepare_save_path(save_path)
    plot_data = _get_plot_data(df, time_col, load_col)
    plot_data["hour"] = plot_data[time_col].dt.hour
    hourly_average = plot_data.groupby("hour")[load_col].mean()

    plt.figure(figsize=(10, 5))
    plt.plot(hourly_average.index, hourly_average.values, marker="o")
    plt.title("Hourly Average Load")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Load")
    plt.xticks(range(0, 24))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_weekday_average_load(df: pd.DataFrame, time_col: str, load_col: str, save_path: str | Path) -> None:
    """绘制星期维度的平均负荷，用于比较工作日和周末差异。"""
    save_path = _prepare_save_path(save_path)
    plot_data = _get_plot_data(df, time_col, load_col)
    plot_data["dayofweek"] = plot_data[time_col].dt.dayofweek
    weekday_average = plot_data.groupby("dayofweek")[load_col].mean()

    weekday_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    plt.figure(figsize=(9, 5))
    plt.bar(weekday_average.index, weekday_average.values)
    plt.title("Weekday Average Load")
    plt.xlabel("Day of Week")
    plt.ylabel("Average Load")
    plt.xticks(range(7), weekday_names)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_monthly_average_load(df: pd.DataFrame, time_col: str, load_col: str, save_path: str | Path) -> None:
    """绘制月份平均负荷，用于观察季节性变化。"""
    save_path = _prepare_save_path(save_path)
    plot_data = _get_plot_data(df, time_col, load_col)
    plot_data["month"] = plot_data[time_col].dt.month
    monthly_average = plot_data.groupby("month")[load_col].mean()

    plt.figure(figsize=(10, 5))
    plt.bar(monthly_average.index, monthly_average.values)
    plt.title("Monthly Average Load")
    plt.xlabel("Month")
    plt.ylabel("Average Load")
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_missing_values(df: pd.DataFrame, save_path: str | Path) -> None:
    """绘制各列缺失值数量，用于快速定位数据质量问题。"""
    save_path = _prepare_save_path(save_path)
    missing_counts = df.isna().sum().sort_values(ascending=False)

    plt.figure(figsize=(12, 5))
    plt.bar(missing_counts.index.astype(str), missing_counts.values)
    plt.title("Missing Values by Column")
    plt.xlabel("Column")
    plt.ylabel("Missing Values")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
