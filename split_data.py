"""训练集、验证集、测试集划分模块。

本阶段只按照时间顺序切分 X.npy 和 y.npy。
不随机打乱、不做标准化、不训练模型。
"""

from pathlib import Path

import numpy as np


def load_sequences(input_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """从 data/processed 读取 X.npy 和 y.npy。"""
    input_dir = Path(input_dir)
    x_path = input_dir / "X.npy"
    y_path = input_dir / "y.npy"

    if not x_path.exists():
        raise FileNotFoundError(f"找不到 {x_path}，请先运行第五部分构造 X.npy。")
    if not y_path.exists():
        raise FileNotFoundError(f"找不到 {y_path}，请先运行第五部分构造 y.npy。")

    X = np.load(x_path)
    y = np.load(y_path)

    if len(X) != len(y):
        raise ValueError(f"X 和 y 样本数不一致：len(X)={len(X)}, len(y)={len(y)}")

    return X, y


def split_by_time_order(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按原始时间顺序切分数据集。

    前 70% 为训练集，中间 15% 为验证集，最后剩余部分为测试集。
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio 必须在 0 和 1 之间。")
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio 必须在 0 和 1 之间。")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio 必须小于 1，剩余部分作为测试集。")

    total_samples = len(X)
    train_end = int(total_samples * train_ratio)
    val_end = train_end + int(total_samples * val_ratio)

    X_train = X[:train_end]
    y_train = y[:train_end]
    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    X_test = X[val_end:]
    y_test = y[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test


def save_splits(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: str | Path,
) -> None:
    """保存训练集、验证集和测试集。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)


def _write_split_report(
    X: np.ndarray,
    y: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path,
) -> Path:
    """生成切分报告，记录每个数据集的样本数和 shape。"""
    project_dir = output_dir.resolve().parents[1]
    report_path = project_dir / "results" / "split_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        saved_dir = output_dir.resolve().relative_to(project_dir)
    except ValueError:
        saved_dir = output_dir

    lines = [
        "Train/Validation/Test Split Report",
        "=" * 80,
        f"Total samples: {len(X)}",
        f"Train samples: {len(X_train)}",
        f"Validation samples: {len(X_val)}",
        f"Test samples: {len(X_test)}",
        f"X_train.shape: {X_train.shape}",
        f"X_val.shape: {X_val.shape}",
        f"X_test.shape: {X_test.shape}",
        f"y_train.shape: {y_train.shape}",
        f"y_val.shape: {y_val.shape}",
        f"y_test.shape: {y_test.shape}",
        "Keep time order: True",
        f"Saved directory: {saved_dir}",
        f"X_train saved path: {saved_dir / 'X_train.npy'}",
        f"y_train saved path: {saved_dir / 'y_train.npy'}",
        f"X_val saved path: {saved_dir / 'X_val.npy'}",
        f"y_val saved path: {saved_dir / 'y_val.npy'}",
        f"X_test saved path: {saved_dir / 'X_test.npy'}",
        f"y_test saved path: {saved_dir / 'y_test.npy'}",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def build_splits(
    input_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取 X/y，按时间顺序切分并保存结果。"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    X, y = load_sequences(input_dir)
    X_train, y_train, X_val, y_val, X_test, y_test = split_by_time_order(
        X,
        y,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )
    save_splits(X_train, y_train, X_val, y_val, X_test, y_test, output_dir)
    report_path = _write_split_report(
        X,
        y,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        output_dir,
    )

    print(f"训练集样本数：{len(X_train)}")
    print(f"验证集样本数：{len(X_val)}")
    print(f"测试集样本数：{len(X_test)}")
    print(f"数据切分文件已保存到：{output_dir}")
    print(f"数据切分报告已保存到：{report_path}")
    return X_train, y_train, X_val, y_val, X_test, y_test
