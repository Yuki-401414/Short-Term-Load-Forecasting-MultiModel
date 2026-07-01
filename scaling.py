"""数据标准化模块。

本阶段只标准化输入特征 X，不标准化目标值 y。
标准化器只在训练集上 fit，验证集和测试集只做 transform，避免数据泄漏。
"""

from pathlib import Path
import pickle

import numpy as np
from sklearn.preprocessing import StandardScaler


def load_splits(input_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取已经按时间顺序切分好的 X_train、X_val、X_test。"""
    input_dir = Path(input_dir)
    paths = {
        "X_train": input_dir / "X_train.npy",
        "X_val": input_dir / "X_val.npy",
        "X_test": input_dir / "X_test.npy",
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}，请先完成第六部分数据集切分。")

    X_train = np.load(paths["X_train"])
    X_val = np.load(paths["X_val"])
    X_test = np.load(paths["X_test"])
    return X_train, X_val, X_test


def fit_feature_scaler(X_train: np.ndarray) -> StandardScaler:
    """只使用训练集拟合 StandardScaler。

    X_train 是三维数组：[样本数, lookback, 特征数]。
    StandardScaler 只能处理二维数组，所以先 reshape 为：
    [样本数 * lookback, 特征数]。
    """
    if X_train.ndim != 3:
        raise ValueError(f"X_train 应该是三维数组，当前 shape={X_train.shape}")

    sample_count, lookback, feature_count = X_train.shape
    X_train_2d = X_train.reshape(sample_count * lookback, feature_count)

    scaler = StandardScaler()
    scaler.fit(X_train_2d)
    return scaler


def transform_features(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    """使用训练集得到的 scaler 标准化任意 X，并 reshape 回三维。"""
    if X.ndim != 3:
        raise ValueError(f"X 应该是三维数组，当前 shape={X.shape}")

    original_shape = X.shape
    sample_count, lookback, feature_count = original_shape
    X_2d = X.reshape(sample_count * lookback, feature_count)
    X_scaled_2d = scaler.transform(X_2d)
    return X_scaled_2d.reshape(original_shape).astype(np.float32)


def save_scaled_data(
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    output_dir: str | Path,
) -> None:
    """保存标准化后的 X_train、X_val、X_test。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X_train_scaled.npy", X_train_scaled)
    np.save(output_dir / "X_val_scaled.npy", X_val_scaled)
    np.save(output_dir / "X_test_scaled.npy", X_test_scaled)


def save_scaler(scaler: StandardScaler, output_path: str | Path) -> None:
    """保存训练集拟合得到的 scaler，供后续模型训练和推理复用。"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("wb") as file:
        pickle.dump(scaler, file)


def _write_scaling_report(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    scaler_path: Path,
    output_dir: Path,
) -> Path:
    """生成标准化报告。"""
    project_dir = output_dir.resolve().parents[1]
    report_path = project_dir / "results" / "scaling_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        relative_scaler_path = scaler_path.resolve().relative_to(project_dir)
    except ValueError:
        relative_scaler_path = scaler_path

    lines = [
        "Scaling Report",
        "=" * 80,
        f"X_train original shape: {X_train.shape}",
        f"X_val original shape: {X_val.shape}",
        f"X_test original shape: {X_test.shape}",
        f"X_train_scaled shape: {X_train_scaled.shape}",
        f"X_val_scaled shape: {X_val_scaled.shape}",
        f"X_test_scaled shape: {X_test_scaled.shape}",
        f"Scaler saved path: {relative_scaler_path}",
        "Scaler fit data: X_train only",
        "y_train/y_val/y_test are not scaled.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def build_scaled_dataset(input_dir: str | Path, output_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """执行第七部分标准化流程。"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    X_train, X_val, X_test = load_splits(input_dir)
    scaler = fit_feature_scaler(X_train)

    X_train_scaled = transform_features(X_train, scaler)
    X_val_scaled = transform_features(X_val, scaler)
    X_test_scaled = transform_features(X_test, scaler)

    save_scaled_data(X_train_scaled, X_val_scaled, X_test_scaled, output_dir)

    project_dir = output_dir.resolve().parents[1]
    scaler_path = project_dir / "models" / "scaler_x.pkl"
    save_scaler(scaler, scaler_path)

    report_path = _write_scaling_report(
        X_train,
        X_val,
        X_test,
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        scaler_path,
        output_dir,
    )

    print(f"X_train_scaled shape: {X_train_scaled.shape}")
    print(f"X_val_scaled shape: {X_val_scaled.shape}")
    print(f"X_test_scaled shape: {X_test_scaled.shape}")
    print(f"scaler 已保存到：{scaler_path}")
    print(f"标准化报告已保存到：{report_path}")
    return X_train_scaled, X_val_scaled, X_test_scaled
