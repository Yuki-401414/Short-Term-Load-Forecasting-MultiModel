
from pathlib import Path

import pandas as pd

from src.dataset import build_dataset
from src.features import build_features
from src.preprocess import (
    clean_datetime_column,
    clean_outliers_iqr,
    detect_outliers_iqr,
    guess_file_type,
    handle_missing_values,
    load_csv_files,
    load_energy_data,
    load_weather_data,
    merge_energy_weather,
    remove_duplicate_timestamps,
    save_processed_data,
)
from src.visualize import (
    plot_hourly_average_load,
    plot_load_time_series,
    plot_missing_values,
    plot_monthly_average_load,
    plot_weekday_average_load,
)
from src.split_data import build_splits
from src.scaling import build_scaled_dataset
from src.train_ml import run_ml_experiments
from src.train_deep import run_deep_experiments
from src.plot_results import build_result_visualizations

# 获取当前main.py文件所在的文件夹
BASE_DIR = Path(__file__).parent
# 拼接出data/raw完整路径
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURE_DIR = BASE_DIR / "results" / "figures"
RESULTS_DIR = BASE_DIR / "results"
REPORT_PATH = BASE_DIR / "results" / "cleaning_report.txt"
CLEANED_DATA_PATH = PROCESSED_DIR / "cleaned_data.csv"
FEATURED_DATA_PATH = PROCESSED_DIR / "featured_data.csv"

# 如果自动识别负荷列失败，可以在这里手动指定，例如：
# LOAD_COL = "ES_load_actual_entsoe_transparency"
LOAD_COL = None

LOAD_COLUMN_KEYWORDS = ("load", "consumption", "demand", "energy", "power", "mw")


def print_step(title: str) -> None:
    """打印清晰的阶段标题，方便观察完整 pipeline 运行进度。"""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def detect_time_column(df: pd.DataFrame) -> str:
    """从已经读取好的数据中找 datetime 类型的时间列。"""
    datetime_columns = [
        column for column in df.columns if pd.api.types.is_datetime64_any_dtype(df[column])
    ]
    if datetime_columns:
        return datetime_columns[0]

    raise ValueError("无法自动判断时间列，请检查 preprocess.py 中的时间列识别逻辑。")


def detect_load_column(df: pd.DataFrame) -> str:
    """自动识别负荷列；失败时提示在 main.py 顶部手动指定 LOAD_COL。"""
    if LOAD_COL is not None:
        if LOAD_COL not in df.columns:
            raise ValueError(f"手动指定的 LOAD_COL={LOAD_COL} 不在数据列中，请检查列名。")
        return LOAD_COL

    for column in df.columns:
        column_lower = str(column).lower()
        if any(keyword in column_lower for keyword in LOAD_COLUMN_KEYWORDS):
            numeric_values = pd.to_numeric(df[column], errors="coerce")
            if numeric_values.notna().sum() > 0:
                return column

    raise ValueError(
        "无法自动判断负荷列。请打开 main.py，在顶部把 LOAD_COL 设置为实际负荷列名，"
        f"例如 LOAD_COL = 'your_load_column'。当前列名：{list(df.columns)}"
    )


def create_load_visualizations(energy_df: pd.DataFrame) -> None:
    """生成负荷数据的基础可视化图片。"""
    time_col = detect_time_column(energy_df)
    load_col = detect_load_column(energy_df)

    print(f"用于可视化的时间列：{time_col}")
    print(f"用于可视化的负荷列：{load_col}")

    # 1. 原始负荷时间序列图：查看长期趋势和波动。
    plot_load_time_series(
        energy_df,
        time_col,
        load_col,
        FIGURE_DIR / "load_time_series.png",
    )

    # 2. 小时平均负荷图：查看一天内不同时段的用电规律。
    plot_hourly_average_load(
        energy_df,
        time_col,
        load_col,
        FIGURE_DIR / "hourly_average_load.png",
    )

    # 3. 星期平均负荷图：查看工作日和周末的负荷差异。
    plot_weekday_average_load(
        energy_df,
        time_col,
        load_col,
        FIGURE_DIR / "weekday_average_load.png",
    )

    # 4. 月份平均负荷图：查看季节性变化。
    plot_monthly_average_load(
        energy_df,
        time_col,
        load_col,
        FIGURE_DIR / "monthly_average_load.png",
    )

    # 5. 缺失值统计图：查看每一列的数据缺失情况。
    plot_missing_values(
        energy_df,
        FIGURE_DIR / "missing_values.png",
    )

    print(f"可视化图片已保存到：{FIGURE_DIR}")


def count_duplicate_timestamps(df: pd.DataFrame, time_col: str) -> int:
    """统计重复时间戳数量。"""
    return int(df.duplicated(subset=[time_col]).sum())


def prepare_single_dataset_for_cleaning(
    df: pd.DataFrame,
    time_col: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """清洗单个数据表，并返回清洗统计信息。"""
    original_rows = len(df)

    cleaned = clean_datetime_column(df, time_col)
    duplicate_count = count_duplicate_timestamps(cleaned, time_col)
    cleaned = remove_duplicate_timestamps(cleaned, time_col)

    missing_before = cleaned.isna().sum().to_dict()
    cleaned = handle_missing_values(cleaned, method="time_interpolate")
    missing_after_initial_fill = cleaned.isna().sum().to_dict()

    numeric_cols = cleaned.select_dtypes(include="number").columns.tolist()
    outlier_counts = detect_outliers_iqr(cleaned, numeric_cols)
    cleaned = clean_outliers_iqr(cleaned, numeric_cols)
    cleaned = handle_missing_values(cleaned, method="time_interpolate")
    missing_after = cleaned.isna().sum().to_dict()

    stats = {
        "original_rows": original_rows,
        "cleaned_rows": len(cleaned),
        "duplicate_count": duplicate_count,
        "missing_before": missing_before,
        "missing_after_initial_fill": missing_after_initial_fill,
        "missing_after": missing_after,
        "outlier_counts": outlier_counts,
    }
    return cleaned, stats


def write_cleaning_report(
    report_path: Path,
    energy_stats: dict[str, object],
    weather_stats: dict[str, object] | None,
    merged_rows: int,
    output_path: Path,
) -> None:
    """保存清洗报告，方便后续写项目文档和简历描述。"""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "Cleaning Report",
        "=" * 80,
        "",
        "[Energy Data]",
        f"Original rows: {energy_stats['original_rows']}",
        f"Rows after cleaning: {energy_stats['cleaned_rows']}",
        f"Duplicate timestamps handled: {energy_stats['duplicate_count']}",
        f"Missing values before handling: {energy_stats['missing_before']}",
        f"Missing values after initial handling: {energy_stats['missing_after_initial_fill']}",
        f"Missing values after outlier handling: {energy_stats['missing_after']}",
        f"Outliers detected by IQR: {energy_stats['outlier_counts']}",
        "",
    ]

    if weather_stats is not None:
        lines.extend(
            [
                "[Weather Data]",
                f"Original rows: {weather_stats['original_rows']}",
                f"Rows after cleaning: {weather_stats['cleaned_rows']}",
                f"Duplicate timestamps handled: {weather_stats['duplicate_count']}",
                f"Missing values before handling: {weather_stats['missing_before']}",
                f"Missing values after initial handling: {weather_stats['missing_after_initial_fill']}",
                f"Missing values after outlier handling: {weather_stats['missing_after']}",
                f"Outliers detected by IQR: {weather_stats['outlier_counts']}",
                "",
            ]
        )

    lines.extend(
        [
            "[Final Dataset]",
            f"Final rows after merge: {merged_rows}",
            f"Final saved path: {output_path}",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_cleaning_pipeline(
    energy_df: pd.DataFrame,
    weather_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """执行第三阶段数据清洗，并保存 cleaned_data.csv 和 cleaning_report.txt。"""
    energy_time_col = detect_time_column(energy_df)
    energy_cleaned, energy_stats = prepare_single_dataset_for_cleaning(energy_df, energy_time_col)

    weather_stats = None
    final_data = energy_cleaned

    if weather_df is not None:
        weather_time_col = detect_time_column(weather_df)
        weather_cleaned, weather_stats = prepare_single_dataset_for_cleaning(weather_df, weather_time_col)

        # 合并前统一时间列名，方便后续特征工程只处理一个时间字段。
        if weather_time_col != energy_time_col:
            weather_cleaned = weather_cleaned.rename(columns={weather_time_col: energy_time_col})

        final_data = merge_energy_weather(energy_cleaned, weather_cleaned, energy_time_col)

    save_processed_data(final_data, CLEANED_DATA_PATH)
    write_cleaning_report(
        REPORT_PATH,
        energy_stats,
        weather_stats,
        len(final_data),
        CLEANED_DATA_PATH,
    )

    print(f"清洗后的数据已保存到：{CLEANED_DATA_PATH}")
    print(f"清洗报告已保存到：{REPORT_PATH}")
    return final_data


def main() -> None:
    """Run the complete short-term load forecasting pipeline.

    当前默认从头到尾重新运行并覆盖中间结果，保证各阶段产物一致。
    """
    print_step("Step 1: Load raw data")
    csv_files = sorted(RAW_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("data/raw 目录下没有 CSV 文件，请先放入原始数据。")

    print(f"发现 {len(csv_files)} 个 CSV 文件。")

    # 如果文件名能判断类型，就调用更明确的读取函数；否则使用通用读取函数。
    unknown_files = []
    energy_df = None
    weather_df = None
    for csv_file in csv_files:
        file_type = guess_file_type(csv_file)
        if file_type == "energy":
            energy_df = load_energy_data(csv_file)
        elif file_type == "weather":
            weather_df = load_weather_data(csv_file)
        else:
            unknown_files.append(csv_file)

    if unknown_files:
        print("发现无法从文件名判断类型的 CSV，使用通用读取函数处理。")
        load_csv_files(RAW_DIR)

    if energy_df is None:
        raise ValueError("没有找到可用于可视化的负荷数据文件，请检查 data/raw 中的文件名。")

    print_step("Step 2: Visualize raw data")
    create_load_visualizations(energy_df)

    print_step("Step 3: Clean data")
    run_cleaning_pipeline(energy_df, weather_df)

    print_step("Step 4: Feature engineering")
    build_features(CLEANED_DATA_PATH, FEATURED_DATA_PATH)

    print_step("Step 5: Build sequence dataset")
    build_dataset(FEATURED_DATA_PATH, PROCESSED_DIR, lookback=24, horizon=1)

    print_step("Step 6: Split train/val/test")
    build_splits(PROCESSED_DIR, PROCESSED_DIR, train_ratio=0.7, val_ratio=0.15)

    print_step("Step 7: Scale features")
    build_scaled_dataset(PROCESSED_DIR, PROCESSED_DIR)

    print_step("Step 8: Train traditional ML models")
    run_ml_experiments(PROCESSED_DIR, RESULTS_DIR)

    print_step("Step 9: Train deep learning models")
    run_deep_experiments(PROCESSED_DIR, RESULTS_DIR)

    print_step("Step 10: Evaluate and visualize results")
    build_result_visualizations(RESULTS_DIR, FIGURE_DIR)

    print("\nPipeline finished successfully.")


if __name__ == "__main__":
    main()
