"""监督学习样本构造模块。

本阶段把 featured_data.csv 转换为时间序列模型可用的 X/y 样本。
不做训练集划分、不做标准化、不训练模型，也不构造具体的 LSTM 模型。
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


def infer_time_col(df: pd.DataFrame) -> str:
    """自动识别时间列。

    如果识别失败，提示用户在 build_dataset 中手动指定 time_col。
    """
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
        "无法自动识别时间列。请在 build_dataset 中手动指定 time_col，"
        f"例如 time_col='utc_timestamp'。当前列名：{list(df.columns)}"
    )


def infer_target_col(df: pd.DataFrame) -> str:
    """自动识别目标负荷列。

    如果识别失败，提示用户在 build_dataset 中手动指定 target_col。
    """
    for column in df.columns:
        column_lower = str(column).strip().lower().replace(" ", "_")
        if any(keyword in column_lower for keyword in TARGET_COLUMN_KEYWORDS):
            values = pd.to_numeric(df[column], errors="coerce")
            if values.notna().sum() > 0:
                return column

    raise ValueError(
        "无法自动识别目标负荷列。请在 build_dataset 中手动指定 target_col，"
        "例如 target_col='ES_load_actual_entsoe_transparency'。"
        f"当前列名：{list(df.columns)}"
    )


def get_feature_columns(df: pd.DataFrame, time_col: str, target_col: str) -> list[str]:
    """获取模型输入特征列。

    feature_cols 不包含时间列；只保留数值列，避免把时间字符串等文本字段放入 X。
    注意：这里保留 target_col，表示模型可以使用过去 lookback 小时的历史负荷值。
    """
    feature_cols: list[str] = []

    for column in df.columns:
        if column == time_col:
            continue

        numeric_values = pd.to_numeric(df[column], errors="coerce")
        if numeric_values.notna().sum() > 0:
            feature_cols.append(column)

    if target_col not in feature_cols:
        raise ValueError(
            f"目标列 {target_col} 不是可用数值列，无法构造监督学习样本。"
        )

    return feature_cols


def create_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    lookback: int = 24,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """构造监督学习样本。

    X 使用过去 lookback 个时间步的特征序列；
    y 使用第 lookback + horizon - 1 个位置的目标负荷值。
    """
    if lookback <= 0:
        raise ValueError("lookback 必须大于 0。")
    if horizon <= 0:
        raise ValueError("horizon 必须大于 0。")

    sample_count = len(df) - lookback - horizon + 1
    if sample_count <= 0:
        raise ValueError(
            "数据行数不足，无法构造序列样本。"
            f"当前行数={len(df)}, lookback={lookback}, horizon={horizon}。"
        )

    feature_values = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    target_values = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float32)

    X = np.empty((sample_count, lookback, len(feature_cols)), dtype=np.float32)
    y = np.empty((sample_count,), dtype=np.float32)

    for index in range(sample_count):
        X[index] = feature_values[index : index + lookback]
        target_index = index + lookback + horizon - 1
        y[index] = target_values[target_index]

    return X, y


def save_sequences(X: np.ndarray, y: np.ndarray, output_dir: str | Path) -> None:
    """保存 X.npy 和 y.npy。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "X.npy", X)
    np.save(output_dir / "y.npy", y)


def _write_feature_columns(feature_cols: list[str], output_dir: Path) -> Path:
    """保存特征列名，方便后续模型训练时对齐输入维度。"""
    feature_path = output_dir / "feature_columns.txt"
    feature_path.write_text("\n".join(feature_cols) + "\n", encoding="utf-8")
    return feature_path


def _write_dataset_report(
    input_rows: int,
    lookback: int,
    horizon: int,
    X: np.ndarray,
    y: np.ndarray,
    feature_cols: list[str],
    output_dir: Path,
) -> Path:
    """保存数据集构造报告。"""
    project_dir = output_dir.resolve().parents[1]
    report_path = project_dir / "results" / "dataset_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        saved_dir = output_dir.resolve().relative_to(project_dir)
    except ValueError:
        saved_dir = output_dir

    lines = [
        "Dataset Construction Report",
        "=" * 80,
        f"Original featured_data.csv rows: {input_rows}",
        f"lookback: {lookback}",
        f"horizon: {horizon}",
        f"X.shape: {X.shape}",
        f"y.shape: {y.shape}",
        f"Number of feature columns: {len(feature_cols)}",
        f"Saved directory: {saved_dir}",
        f"X saved path: {saved_dir / 'X.npy'}",
        f"y saved path: {saved_dir / 'y.npy'}",
        f"Feature columns path: {saved_dir / 'feature_columns.txt'}",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def build_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    lookback: int = 24,
    horizon: int = 1,
    time_col: str | None = None,
    target_col: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """读取 featured_data.csv，构造并保存监督学习样本。"""
    input_path = Path(input_path)
    output_dir = Path(output_dir)

    df = pd.read_csv(input_path)
    input_rows = len(df)

    if time_col is None:
        time_col = infer_time_col(df)
    elif time_col not in df.columns:
        raise ValueError(f"手动指定的 time_col='{time_col}' 不在数据列中。当前列名：{list(df.columns)}")

    if target_col is None:
        target_col = infer_target_col(df)
    elif target_col not in df.columns:
        raise ValueError(f"手动指定的 target_col='{target_col}' 不在数据列中。当前列名：{list(df.columns)}")

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce", utc=True)
    df = df.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

    feature_cols = get_feature_columns(df, time_col, target_col)

    # 丢弃特征列或目标列仍存在缺失值的行，保证保存的 numpy 数组可以直接用于后续建模。
    before_drop_rows = len(df)
    df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)
    dropped_rows = before_drop_rows - len(df)
    if dropped_rows > 0:
        print(f"构造样本前删除了 {dropped_rows} 行仍含缺失值的数据。")

    X, y = create_sequences(df, feature_cols, target_col, lookback=lookback, horizon=horizon)
    save_sequences(X, y, output_dir)
    feature_path = _write_feature_columns(feature_cols, output_dir)
    report_path = _write_dataset_report(input_rows, lookback, horizon, X, y, feature_cols, output_dir)

    print(f"数据集构造使用的时间列：{time_col}")
    print(f"数据集构造使用的目标列：{target_col}")
    print(f"使用的特征数量：{len(feature_cols)}")
    print(f"X.npy 和 y.npy 已保存到：{output_dir}")
    print(f"特征列清单已保存到：{feature_path}")
    print(f"数据集构造报告已保存到：{report_path}")
    return X, y
