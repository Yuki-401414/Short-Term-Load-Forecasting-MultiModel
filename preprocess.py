"""数据读取与基础检查模块。

当前阶段只负责读取 data/raw 目录下的 CSV 文件，并完成时间列识别、
时间类型转换、按时间排序和基础信息打印，不做模型训练和复杂特征工程。
"""

from pathlib import Path

import pandas as pd


# 常见时间列名称。后续如果遇到新的数据集，可以在这里补充关键词。
TIME_COLUMN_KEYWORDS = (
    "datetime",
    "timestamp",
    "time",
    "date",
    "utc_timestamp",
    "cet_cest_timestamp",
    "Datetime",
    "Date",
)


ENERGY_KEYWORDS = ("load", "consumption", "demand", "energy", "power", "mw")
WEATHER_KEYWORDS = ("weather", "temperature", "precipitation", "cloud", "irradiance")


def _looks_like_time_column(column_name: str) -> bool:
    """判断列名是否像时间列。

    这里刻意避免把很长的说明文本误判成时间列。
    """
    normalized = column_name.strip().strip("#").strip().lower()
    if len(normalized) > 60:
        return False

    exact_names = {keyword.lower() for keyword in TIME_COLUMN_KEYWORDS}
    if normalized in exact_names:
        return True

    return (
        normalized.endswith("_time")
        or normalized.endswith("_date")
        or normalized.endswith("_datetime")
        or normalized.endswith("_timestamp")
    )


def _detect_header_row(file_path: str | Path, max_lines: int = 30) -> int:
    """自动判断 CSV 表头所在行。

    有些公开数据集会在 CSV 开头放说明文字，真正表头不一定在第一行。
    这里会在前 max_lines 行中寻找包含常见时间列名的行。
    """
    file_path = Path(file_path)
    with file_path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file):
            if line_number >= max_lines:
                break

            columns = [item.strip().strip('"').strip("'") for item in line.split(",")]
            if any(_looks_like_time_column(column) for column in columns):
                return line_number

    # 找不到表头时默认按第一行读取，让后续列名检测给出更明确的报错。
    return 0


def _read_csv_with_auto_header(file_path: str | Path) -> pd.DataFrame:
    """读取 CSV，并尽量自动跳过文件开头的说明行。"""
    file_path = Path(file_path)
    header_row = _detect_header_row(file_path)
    return pd.read_csv(file_path, skiprows=header_row)


def _detect_time_column(data: pd.DataFrame, file_path: str | Path | None = None) -> str:
    """自动识别时间列。

    如果无法识别，会提示用户需要手动指定列名。
    """
    for column in data.columns:
        if _looks_like_time_column(str(column)):
            return str(column)

    location = f" 文件：{file_path}" if file_path else ""
    raise ValueError(
        "无法自动识别时间列。"
        f"{location}\n"
        f"当前列名：{list(data.columns)}\n"
        "请检查 CSV 表头，或在代码中手动指定时间列名，例如 datetime、time、date、timestamp、Datetime、Date。"
    )


def _prepare_time_series_data(data: pd.DataFrame, file_path: str | Path) -> pd.DataFrame:
    """统一处理时间列：转换 datetime、删除无效时间、按时间升序排序。"""
    time_column = _detect_time_column(data, file_path)

    prepared = data.copy()
    prepared[time_column] = pd.to_datetime(prepared[time_column], errors="coerce", utc=True)

    invalid_time_count = int(prepared[time_column].isna().sum())
    if invalid_time_count > 0:
        print(f"提示：{Path(file_path).name} 中有 {invalid_time_count} 行时间无法解析，已在排序前删除。")
        prepared = prepared.dropna(subset=[time_column])

    prepared = prepared.sort_values(time_column).reset_index(drop=True)
    return prepared


def print_data_info(data: pd.DataFrame, file_path: str | Path) -> None:
    """打印单个数据文件的基础信息。"""
    time_column = _detect_time_column(data, file_path)
    missing_values = int(data.isna().sum().sum())

    print("=" * 80)
    print(f"文件：{Path(file_path).name}")
    print(f"数据规模：{data.shape[0]} 行，{data.shape[1]} 列")
    print(f"列名：{list(data.columns)}")
    print(f"识别到的时间列：{time_column}")

    if data.empty:
        print("时间范围：数据为空")
    else:
        print(f"时间范围：{data[time_column].min()} 至 {data[time_column].max()}")

    print(f"缺失值数量：{missing_values}")


def load_csv_files(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """读取 raw_dir 目录下所有 CSV 文件。

    Args:
        raw_dir: 原始数据目录。

    Returns:
        一个字典，键为文件名，值为读取并按时间排序后的 DataFrame。
    """
    raw_path = Path(raw_dir)
    csv_files = sorted(raw_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"在 {raw_path} 下没有找到 CSV 文件。请先把原始数据放入 data/raw/。")

    datasets: dict[str, pd.DataFrame] = {}
    for csv_file in csv_files:
        data = _read_csv_with_auto_header(csv_file)
        data = _prepare_time_series_data(data, csv_file)
        datasets[csv_file.name] = data
        print_data_info(data, csv_file)

    return datasets


def load_energy_data(file_path: str | Path) -> pd.DataFrame:
    """读取电力负荷/用电量 CSV 数据。"""
    data = _read_csv_with_auto_header(file_path)
    data = _prepare_time_series_data(data, file_path)
    print_data_info(data, file_path)
    return data


def load_weather_data(file_path: str | Path) -> pd.DataFrame:
    """读取天气 CSV 数据。"""
    data = _read_csv_with_auto_header(file_path)
    data = _prepare_time_series_data(data, file_path)
    print_data_info(data, file_path)
    return data


def guess_file_type(file_path: str | Path) -> str:
    """根据文件名简单判断数据类型，方便 main.py 调用对应读取函数。"""
    name = Path(file_path).name.lower()

    if any(keyword in name for keyword in ENERGY_KEYWORDS):
        return "energy"
    if any(keyword in name for keyword in WEATHER_KEYWORDS):
        return "weather"
    return "generic"


def clean_datetime_column(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """统一清洗时间列：转换为 datetime、删除无效时间、按时间升序排列。"""
    cleaned = df.copy()
    cleaned[time_col] = pd.to_datetime(cleaned[time_col], errors="coerce", utc=True)
    cleaned = cleaned.dropna(subset=[time_col])
    cleaned = cleaned.sort_values(time_col).reset_index(drop=True)
    return cleaned


def remove_duplicate_timestamps(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    """删除重复时间戳，只保留同一时间的第一条记录。"""
    cleaned = df.sort_values(time_col).copy()
    cleaned = cleaned.drop_duplicates(subset=[time_col], keep="first")
    return cleaned.reset_index(drop=True)


def _get_datetime_column(df: pd.DataFrame) -> str | None:
    """寻找 DataFrame 中的 datetime 类型列。"""
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            return column
    return None


def handle_missing_values(df: pd.DataFrame, method: str = "time_interpolate") -> pd.DataFrame:
    """处理缺失值。

    数值列优先使用时间插值；如果没有时间列，则退化为普通线性插值。
    插值后再使用前向填充和后向填充，尽量处理首尾缺失值。
    """
    cleaned = df.copy()
    numeric_cols = cleaned.select_dtypes(include="number").columns.tolist()
    other_cols = [column for column in cleaned.columns if column not in numeric_cols]

    if method == "time_interpolate":
        time_col = _get_datetime_column(cleaned)
        if time_col is not None and numeric_cols:
            original_index = cleaned.index
            cleaned = cleaned.set_index(time_col)
            cleaned[numeric_cols] = cleaned[numeric_cols].interpolate(method="time")
            cleaned[numeric_cols] = cleaned[numeric_cols].ffill().bfill()
            cleaned = cleaned.reset_index()
            cleaned.index = original_index
        elif numeric_cols:
            cleaned[numeric_cols] = cleaned[numeric_cols].interpolate(method="linear")
            cleaned[numeric_cols] = cleaned[numeric_cols].ffill().bfill()
    elif method == "ffill_bfill":
        cleaned[numeric_cols] = cleaned[numeric_cols].ffill().bfill()
    else:
        raise ValueError("method 只能是 'time_interpolate' 或 'ffill_bfill'。")

    # 非数值列不做复杂处理，只用相邻值补齐，避免引入额外假设。
    for column in other_cols:
        if not pd.api.types.is_datetime64_any_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].ffill().bfill()

    return cleaned


def detect_outliers_iqr(df: pd.DataFrame, numeric_cols: list[str]) -> dict[str, int]:
    """使用 IQR 方法统计每个数值列的异常值数量。"""
    outlier_counts: dict[str, int] = {}

    for column in numeric_cols:
        series = pd.to_numeric(df[column], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            outlier_counts[column] = 0
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_counts[column] = int(((series < lower_bound) | (series > upper_bound)).sum())

    return outlier_counts


def clean_outliers_iqr(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """使用 IQR 方法处理异常值。

    不直接删除整行，而是把异常值替换为 NaN，后续再通过缺失值处理函数插值。
    """
    cleaned = df.copy()

    for column in numeric_cols:
        series = pd.to_numeric(cleaned[column], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        cleaned.loc[outlier_mask, column] = pd.NA

    return cleaned


def merge_energy_weather(
    energy_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    time_col: str,
) -> pd.DataFrame:
    """按照时间列 inner merge 合并负荷数据和天气数据。"""
    if time_col not in energy_df.columns:
        raise ValueError(f"负荷数据中找不到时间列：{time_col}")
    if time_col not in weather_df.columns:
        raise ValueError(f"天气数据中找不到时间列：{time_col}，请先把天气时间列重命名为统一名称。")

    merged = pd.merge(energy_df, weather_df, on=time_col, how="inner")
    merged = merged.sort_values(time_col).reset_index(drop=True)
    return merged


def save_processed_data(df: pd.DataFrame, output_path: str | Path) -> None:
    """保存清洗后的 processed dataset。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

