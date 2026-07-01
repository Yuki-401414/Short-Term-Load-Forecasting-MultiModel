"""特征工程模块。

本阶段基于 data/processed/cleaned_data.csv 构造短期电力负荷预测特征。
注意：这里不做标准化、不训练模型，也不构造 LSTM 序列样本。
"""

from pathlib import Path

import numpy as np
import pandas as pd


TIME_COLUMN_KEYWORDS = (
    "datetime",
    "timestamp",
    "time",
    "date",
    "utc_timestamp",
    "cet_cest_timestamp",
)

TARGET_COLUMN_KEYWORDS = (
    "load",
    "consumption",
    "demand",
    "total_load",
    "actual_load",
    "actual",
    "power",
    "mw",
)


def _detect_time_column(df: pd.DataFrame) -> str:
    """自动识别时间列；失败时提示用户手动指定 time_col。"""
    for column in df.columns:
        column_lower = str(column).strip().lower()
        if column_lower in TIME_COLUMN_KEYWORDS:
            return column
        if column_lower.endswith("_time") or column_lower.endswith("_date"):
            return column

    for column in df.columns:
        parsed = pd.to_datetime(df[column], errors="coerce", utc=True)
        if parsed.notna().mean() >= 0.8:
            return column

    raise ValueError(
        "无法自动识别时间列。请在 build_features 中手动指定 time_col，"
        f"例如 time_col='utc_timestamp'。当前列名：{list(df.columns)}"
    )


def _detect_target_column(df: pd.DataFrame, time_col: str) -> str:
    """自动识别负荷目标列；失败时提示用户手动指定 target_col。"""
    candidate_columns = [column for column in df.columns if column != time_col]

    for column in candidate_columns:
        column_lower = str(column).strip().lower().replace(" ", "_")
        if any(keyword in column_lower for keyword in TARGET_COLUMN_KEYWORDS):
            numeric_values = pd.to_numeric(df[column], errors="coerce")
            if numeric_values.notna().sum() > 0:
                return column

    raise ValueError(
        "无法自动识别负荷目标列。请在 build_features 中手动指定 target_col，"
        "例如 target_col='ES_load_actual_entsoe_transparency'。"
        f"当前列名：{list(df.columns)}"
    )


def add_time_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """添加基础时间特征：小时、星期、月份、是否周末。"""
    featured = df.copy()
    featured[time_col] = pd.to_datetime(featured[time_col], errors="coerce", utc=True)
    featured = featured.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

    featured["hour"] = featured[time_col].dt.hour
    featured["dayofweek"] = featured[time_col].dt.dayofweek
    featured["month"] = featured[time_col].dt.month
    featured["is_weekend"] = featured["dayofweek"].isin([5, 6]).astype(int)
    return featured


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """添加周期编码特征，让模型理解小时、星期、月份的循环关系。"""
    featured = df.copy()

    featured["hour_sin"] = np.sin(2 * np.pi * featured["hour"] / 24)
    featured["hour_cos"] = np.cos(2 * np.pi * featured["hour"] / 24)
    featured["dayofweek_sin"] = np.sin(2 * np.pi * featured["dayofweek"] / 7)
    featured["dayofweek_cos"] = np.cos(2 * np.pi * featured["dayofweek"] / 7)
    featured["month_sin"] = np.sin(2 * np.pi * featured["month"] / 12)
    featured["month_cos"] = np.cos(2 * np.pi * featured["month"] / 12)
    return featured


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """添加滞后负荷特征，例如上一小时、前一天同小时、前一周同小时。"""
    featured = df.copy()
    if lags is None:
        lags = [1, 24, 168]

    for lag in lags:
        featured[f"lag_{lag}"] = featured[target_col].shift(lag)
    return featured


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """添加滚动统计特征，用历史负荷均值和波动描述近期趋势。"""
    featured = df.copy()
    if windows is None:
        windows = [24, 168]

    # shift(1) 表示只使用当前时刻之前的历史负荷，避免把当前目标值泄露进特征。
    history = featured[target_col].shift(1)
    for window in windows:
        featured[f"rolling_mean_{window}"] = history.rolling(window=window).mean()
        featured[f"rolling_std_{window}"] = history.rolling(window=window).std()
    return featured


def _write_feature_report(
    input_rows: int,
    output_rows: int,
    added_features: list[str],
    dropped_rows: int,
    output_path: Path,
) -> None:
    """保存特征工程报告。"""
    project_dir = output_path.resolve().parents[2]
    report_path = project_dir / "results" / "feature_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path = output_path
    try:
        saved_path = output_path.resolve().relative_to(project_dir)
    except ValueError:
        saved_path = output_path

    lines = [
        "Feature Engineering Report",
        "=" * 80,
        f"Original cleaned data rows: {input_rows}",
        f"Rows after feature engineering: {output_rows}",
        f"Rows removed due to lag/rolling missing values: {dropped_rows}",
        f"Added features: {added_features}",
        f"Final saved path: {saved_path}",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def build_features(
    input_path: str | Path,
    output_path: str | Path,
    time_col: str | None = None,
    target_col: str | None = None,
) -> pd.DataFrame:
    """读取清洗后的数据，构造特征，并保存 featured_data.csv。

    Args:
        input_path: 清洗后数据路径，默认使用 data/processed/cleaned_data.csv。
        output_path: 特征数据保存路径。
        time_col: 可选，手动指定时间列。
        target_col: 可选，手动指定负荷目标列。

    Returns:
        完成特征工程后的 DataFrame。
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    df = pd.read_csv(input_path)
    original_rows = len(df)

    if time_col is None:
        time_col = _detect_time_column(df)
    elif time_col not in df.columns:
        raise ValueError(f"手动指定的 time_col='{time_col}' 不在数据列中。当前列名：{list(df.columns)}")

    if target_col is None:
        target_col = _detect_target_column(df, time_col)
    elif target_col not in df.columns:
        raise ValueError(f"手动指定的 target_col='{target_col}' 不在数据列中。当前列名：{list(df.columns)}")

    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    before_columns = set(df.columns)
    featured = add_time_features(df, time_col)
    featured = add_cyclical_time_features(featured)
    featured = add_lag_features(featured, target_col, lags=[1, 24, 168])
    featured = add_rolling_features(featured, target_col, windows=[24, 168])

    added_features = [column for column in featured.columns if column not in before_columns]

    # 只根据本阶段新增特征删除缺失行，避免误删其他暂时不参与建模的字段。
    featured = featured.dropna(subset=added_features).reset_index(drop=True)
    dropped_rows = original_rows - len(featured)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output_path, index=False)
    _write_feature_report(original_rows, len(featured), added_features, dropped_rows, output_path)

    print(f"特征工程使用的时间列：{time_col}")
    print(f"特征工程使用的目标列：{target_col}")
    print(f"特征数据已保存到：{output_path}")
    print(f"特征工程报告已保存到：{output_path.resolve().parents[2] / 'results' / 'feature_report.txt'}")
    return featured
