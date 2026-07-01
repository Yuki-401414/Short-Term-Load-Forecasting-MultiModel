"""传统机器学习模型训练模块。

本阶段训练传统回归模型作为短期负荷预测 baseline。
不会训练深度学习模型，也不会打乱时间序列数据。
"""

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression

from src.metrics import evaluate_regression


def load_scaled_data(input_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取标准化后的 X 和未标准化的 y。"""
    input_dir = Path(input_dir)
    required_files = {
        "X_train": input_dir / "X_train_scaled.npy",
        "X_val": input_dir / "X_val_scaled.npy",
        "X_test": input_dir / "X_test_scaled.npy",
        "y_train": input_dir / "y_train.npy",
        "y_val": input_dir / "y_val.npy",
        "y_test": input_dir / "y_test.npy",
    }

    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}，请先完成第七部分数据标准化。")

    return (
        np.load(required_files["X_train"]),
        np.load(required_files["y_train"]),
        np.load(required_files["X_val"]),
        np.load(required_files["y_val"]),
        np.load(required_files["X_test"]),
        np.load(required_files["y_test"]),
    )


def flatten_sequence_features(X: np.ndarray) -> np.ndarray:
    """把三维序列特征展平成传统机器学习模型可用的二维特征。

    输入 shape: [样本数, lookback, 特征数]
    输出 shape: [样本数, lookback * 特征数]
    """
    if X.ndim != 3:
        raise ValueError(f"X 应该是三维数组，当前 shape={X.shape}")

    sample_count, lookback, feature_count = X.shape
    return X.reshape(sample_count, lookback * feature_count)


def train_persistence_baseline(X_test: np.ndarray, y_test: np.ndarray) -> np.ndarray:
    """构造 Persistence Baseline 的预测结果。

    理想情况下可使用输入序列最后一个时间步的目标负荷特征作为预测。
    但当前 X 已标准化，无法可靠还原目标列，因此退化为使用 y 的前一个值作为简单基线。
    这个基线不会训练模型，只用于提供一个朴素对照。
    """
    if len(y_test) == 0:
        return np.array([])

    y_pred = np.empty_like(y_test, dtype=float)
    y_pred[0] = y_test[0]
    y_pred[1:] = y_test[:-1]
    return y_pred


def train_linear_regression(X_train: np.ndarray, y_train: np.ndarray) -> LinearRegression:
    """训练线性回归模型。"""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestRegressor:
    """训练随机森林模型。

    参数设置偏轻量，保证项目流水线可以在普通电脑上跑通。
    """
    model = RandomForestRegressor(
        n_estimators=30,
        max_depth=18,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train: np.ndarray, y_train: np.ndarray):
    """训练梯度提升模型。

    优先使用 sklearn 的 HistGradientBoostingRegressor，速度通常更适合中等规模数据。
    如果当前 sklearn 环境不支持，则退回 GradientBoostingRegressor。
    """
    try:
        model = HistGradientBoostingRegressor(
            max_iter=120,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=42,
        )
    except TypeError:
        model = GradientBoostingRegressor(random_state=42)

    model.fit(X_train, y_train)
    return model


def _train_xgboost_if_available(X_train: np.ndarray, y_train: np.ndarray):
    """如果环境中安装了 xgboost，则额外训练一个 XGBoostRegressor。"""
    try:
        from xgboost import XGBRegressor
    except ImportError:
        return None

    model = XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_models(
    models: dict[str, object],
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """在验证集和测试集上评估所有模型。"""
    rows: list[dict[str, object]] = []
    predictions_dict: dict[str, dict[str, np.ndarray]] = {}

    for model_name, model in models.items():
        if model_name == "Persistence Baseline":
            val_pred = train_persistence_baseline(X_val, y_val)
            test_pred = train_persistence_baseline(X_test, y_test)
        else:
            val_pred = model.predict(X_val)
            test_pred = model.predict(X_test)

        predictions_dict[model_name] = {
            "val": {"y_true": y_val, "y_pred": val_pred},
            "test": {"y_true": y_test, "y_pred": test_pred},
        }

        for split_name, y_true, y_pred in (
            ("val", y_val, val_pred),
            ("test", y_test, test_pred),
        ):
            metrics = evaluate_regression(y_true, y_pred)
            rows.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "MAE": metrics["MAE"],
                    "RMSE": metrics["RMSE"],
                    "MAPE": metrics["MAPE"],
                }
            )

    return pd.DataFrame(rows), predictions_dict


def _save_models(models: dict[str, object], model_dir: Path) -> dict[str, Path]:
    """保存训练好的传统机器学习模型。"""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_paths: dict[str, Path] = {}

    for model_name, model in models.items():
        safe_name = model_name.lower().replace(" ", "_")
        model_path = model_dir / f"{safe_name}.pkl"

        with model_path.open("wb") as file:
            pickle.dump(model, file)

        model_paths[model_name] = model_path

    return model_paths


def save_ml_results(
    metrics_df: pd.DataFrame,
    predictions_dict: dict[str, dict[str, np.ndarray]],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """保存指标表和预测结果表。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "ml_metrics.csv"
    predictions_path = output_dir / "ml_predictions.csv"

    metrics_df.to_csv(metrics_path, index=False)

    prediction_frames = []
    for model_name, split_predictions in predictions_dict.items():
        for split_name, values in split_predictions.items():
            y_true = values["y_true"]
            y_pred = values["y_pred"]
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "model": model_name,
                        "split": split_name,
                        "sample_index": np.arange(len(y_pred)),
                        "y_true": y_true,
                        "y_pred": y_pred,
                    }
                )
            )

    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    predictions_df.to_csv(predictions_path, index=False)
    return metrics_path, predictions_path


def _write_ml_report(
    metrics_df: pd.DataFrame,
    model_paths: dict[str, Path],
    metrics_path: Path,
    predictions_path: Path,
    output_dir: Path,
) -> Path:
    """生成传统机器学习实验报告。"""
    report_path = output_dir / "ml_report.txt"
    project_dir = output_dir.resolve().parent
    test_metrics = metrics_df[metrics_df["split"] == "test"].copy()
    best_row = test_metrics.loc[test_metrics["MAPE"].idxmin()]
    best_model = best_row["model"]

    relative_model_paths: dict[str, Path] = {}
    for model_name, model_path in model_paths.items():
        try:
            relative_model_paths[model_name] = model_path.resolve().relative_to(project_dir)
        except ValueError:
            relative_model_paths[model_name] = model_path

    try:
        relative_metrics_path = metrics_path.resolve().relative_to(project_dir)
    except ValueError:
        relative_metrics_path = metrics_path

    try:
        relative_predictions_path = predictions_path.resolve().relative_to(project_dir)
    except ValueError:
        relative_predictions_path = predictions_path

    lines = [
        "Traditional Machine Learning Report",
        "=" * 80,
        f"Trained models: {list(model_paths.keys())}",
        "",
        "[Metrics]",
    ]

    for _, row in metrics_df.iterrows():
        lines.append(
            f"{row['model']} | {row['split']} | "
            f"MAE={row['MAE']:.4f}, RMSE={row['RMSE']:.4f}, MAPE={row['MAPE']:.4f}"
        )

    lines.extend(
        [
            "",
            f"Best model by test MAPE: {best_model}",
            "",
            "[Model Paths]",
        ]
    )

    for model_name, model_path in relative_model_paths.items():
        lines.append(f"{model_name}: {model_path}")

    lines.extend(
        [
            "",
            f"Metrics saved path: {relative_metrics_path}",
            f"Predictions saved path: {relative_predictions_path}",
            "",
            "Persistence Baseline note: current X is standardized, so the baseline uses previous y value as a simple fallback.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_ml_experiments(input_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    """运行传统机器学习 baseline 实验。"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    project_dir = output_dir.resolve().parent
    model_dir = project_dir / "models" / "ml"

    X_train, y_train, X_val, y_val, X_test, y_test = load_scaled_data(input_dir)

    X_train_2d = flatten_sequence_features(X_train)
    X_val_2d = flatten_sequence_features(X_val)
    X_test_2d = flatten_sequence_features(X_test)

    models: dict[str, object] = {
        "Persistence Baseline": {"type": "previous_y_baseline"},
        "Linear Regression": train_linear_regression(X_train_2d, y_train),
        "Random Forest": train_random_forest(X_train_2d, y_train),
        "Gradient Boosting": train_gradient_boosting(X_train_2d, y_train),
    }

    xgboost_model = _train_xgboost_if_available(X_train_2d, y_train)
    if xgboost_model is not None:
        models["XGBoost"] = xgboost_model

    metrics_df, predictions_dict = evaluate_models(
        models,
        X_val_2d,
        y_val,
        X_test_2d,
        y_test,
    )
    metrics_path, predictions_path = save_ml_results(metrics_df, predictions_dict, output_dir)
    model_paths = _save_models(models, model_dir)
    report_path = _write_ml_report(metrics_df, model_paths, metrics_path, predictions_path, output_dir)

    print(f"传统机器学习指标已保存到：{metrics_path}")
    print(f"传统机器学习预测结果已保存到：{predictions_path}")
    print(f"传统机器学习模型已保存到：{model_dir}")
    print(f"传统机器学习报告已保存到：{report_path}")
    return metrics_df
