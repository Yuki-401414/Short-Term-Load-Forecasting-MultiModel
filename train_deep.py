"""Deep learning training module for LSTM and GRU.

本模块只训练 LSTM 和 GRU，不实现 CNN-LSTM 或 Transformer。
数据划分沿用前面按时间顺序得到的 train/val/test，不随机重划分。
"""

from pathlib import Path
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import evaluate_regression
from src.models.gru import GRUForecaster
from src.models.lstm import LSTMForecaster


DEFAULT_PARAMS = {
    "epochs": 30,
    "batch_size": 64,
    "hidden_dim": 64,
    "num_layers": 2,
    "learning_rate": 0.001,
    "patience": 5,
}


def set_seed(seed: int = 42) -> None:
    """固定随机种子，尽量让实验结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_scaled_data(input_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取标准化后的 X 和原始单位的 y。"""
    input_dir = Path(input_dir)
    required_files = {
        "X_train": input_dir / "X_train_scaled.npy",
        "X_val": input_dir / "X_val_scaled.npy",
        "X_test": input_dir / "X_test_scaled.npy",
        "y_train": input_dir / "y_train.npy",
        "y_val": input_dir / "y_val.npy",
        "y_test": input_dir / "y_test.npy",
    }

    for path in required_files.values():
        if not path.exists():
            raise FileNotFoundError(f"找不到 {path}，请先完成数据标准化。")

    return (
        np.load(required_files["X_train"]).astype(np.float32),
        np.load(required_files["y_train"]).astype(np.float32),
        np.load(required_files["X_val"]).astype(np.float32),
        np.load(required_files["y_val"]).astype(np.float32),
        np.load(required_files["X_test"]).astype(np.float32),
        np.load(required_files["y_test"]).astype(np.float32),
    )


def create_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """把 numpy 数组转换为 PyTorch DataLoader。"""
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float(),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).float(),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_one_epoch(model, dataloader, criterion, optimizer, device) -> float:
    """训练一个 epoch，并返回平均训练 loss。"""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()

        batch_size = len(X_batch)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate_loss(model, dataloader, criterion, device) -> float:
    """在验证集上计算平均 loss。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)

            batch_size = len(X_batch)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def predict(model, X, device, batch_size: int = 256) -> np.ndarray:
    """对 numpy 格式的 X 做批量预测。"""
    model.eval()
    dataset = TensorDataset(torch.from_numpy(X).float())
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    predictions = []

    with torch.no_grad():
        for (X_batch,) in dataloader:
            X_batch = X_batch.to(device)
            y_pred = model(X_batch)
            predictions.append(y_pred.cpu().numpy())

    return np.concatenate(predictions)


def _fit_y_scaler(y_train: np.ndarray, output_dir: Path) -> StandardScaler:
    """只在训练集 y 上拟合 scaler，并保存到 models/scaler_y.pkl。"""
    project_dir = output_dir.resolve().parent
    scaler_path = project_dir / "models" / "scaler_y.pkl"
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    scaler.fit(y_train.reshape(-1, 1))

    with scaler_path.open("wb") as file:
        pickle.dump(scaler, file)

    return scaler


def _inverse_y(y_scaled: np.ndarray, y_scaler: StandardScaler) -> np.ndarray:
    """把标准化后的预测值还原成原始负荷单位。"""
    return y_scaler.inverse_transform(y_scaled.reshape(-1, 1)).ravel()


def train_model(
    model_name,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    input_dim,
    output_dir,
):
    """训练单个深度学习模型，并返回指标、预测和训练日志。"""
    output_dir = Path(output_dir)
    project_dir = output_dir.resolve().parent
    model_dir = project_dir / "models" / "deep"
    model_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    y_scaler = _fit_y_scaler(y_train, output_dir)
    y_train_scaled = y_scaler.transform(y_train.reshape(-1, 1)).ravel().astype(np.float32)
    y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).ravel().astype(np.float32)

    train_loader, val_loader = create_dataloaders(
        X_train,
        y_train_scaled,
        X_val,
        y_val_scaled,
        batch_size=DEFAULT_PARAMS["batch_size"],
    )

    if model_name.lower() == "lstm":
        model = LSTMForecaster(
            input_dim=input_dim,
            hidden_dim=DEFAULT_PARAMS["hidden_dim"],
            num_layers=DEFAULT_PARAMS["num_layers"],
        )
        model_path = model_dir / "lstm_best.pt"
    elif model_name.lower() == "gru":
        model = GRUForecaster(
            input_dim=input_dim,
            hidden_dim=DEFAULT_PARAMS["hidden_dim"],
            num_layers=DEFAULT_PARAMS["num_layers"],
        )
        model_path = model_dir / "gru_best.pt"
    else:
        raise ValueError("model_name 只能是 'lstm' 或 'gru'。")

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=DEFAULT_PARAMS["learning_rate"])

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    training_logs = []

    for epoch in range(1, DEFAULT_PARAMS["epochs"] + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = evaluate_loss(model, val_loader, criterion, device)

        training_logs.append(
            {
                "model": model_name.upper(),
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), model_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= DEFAULT_PARAMS["patience"]:
            break

    model.load_state_dict(torch.load(model_path, map_location=device))

    val_pred_scaled = predict(model, X_val, device)
    test_pred_scaled = predict(model, X_test, device)
    val_pred = _inverse_y(val_pred_scaled, y_scaler)
    test_pred = _inverse_y(test_pred_scaled, y_scaler)

    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_test, test_pred)

    metrics_rows = [
        {"model": model_name.upper(), "split": "val", **val_metrics},
        {"model": model_name.upper(), "split": "test", **test_metrics},
    ]
    predictions_df = pd.DataFrame(
        {
            "model": model_name.upper(),
            "split": "test",
            "sample_index": np.arange(len(y_test)),
            "y_true": y_test,
            "y_pred": test_pred,
        }
    )

    result = {
        "model_name": model_name.upper(),
        "metrics_rows": metrics_rows,
        "predictions_df": predictions_df,
        "training_logs": training_logs,
        "model_path": model_path,
        "device": str(device),
        "best_val_loss": best_val_loss,
        "params": DEFAULT_PARAMS.copy(),
        "used_y_scaler": True,
    }
    return result


def _write_deep_report(metrics_df: pd.DataFrame, model_results: list[dict], output_dir: Path) -> Path:
    """保存深度学习训练报告。"""
    report_path = output_dir / "deep_report.txt"
    test_metrics = metrics_df[metrics_df["split"] == "test"].copy()
    best_row = test_metrics.loc[test_metrics["MAPE"].idxmin()]

    lines = [
        "Deep Learning Report",
        "=" * 80,
        f"Trained deep learning models: {[item['model_name'] for item in model_results]}",
        f"Use GPU: {torch.cuda.is_available()}",
        "Use y standardization: True",
        f"Main parameters: {DEFAULT_PARAMS}",
        "",
        "[Test Metrics]",
    ]

    for _, row in test_metrics.iterrows():
        lines.append(
            f"{row['model']} | MAE={row['MAE']:.4f}, RMSE={row['RMSE']:.4f}, MAPE={row['MAPE']:.4f}"
        )

    lines.extend(
        [
            "",
            f"Best deep model by test MAPE: {best_row['model']}",
            "",
            "[Model Weight Paths]",
        ]
    )

    project_dir = output_dir.resolve().parent
    for item in model_results:
        model_path = item["model_path"]
        try:
            model_path = model_path.resolve().relative_to(project_dir)
        except ValueError:
            pass
        lines.append(f"{item['model_name']}: {model_path}")

    lines.extend(
        [
            "",
            "Predictions saved path: results/deep_predictions.csv",
            "Metrics saved path: results/deep_metrics.csv",
            "Training log saved path: results/deep_training_log.csv",
            "Y scaler saved path: models/scaler_y.pkl",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _safe_to_csv(df: pd.DataFrame, output_path: Path) -> None:
    """保存 CSV，兼容 Windows/OneDrive 偶发文件占用。

    如果目标文件正在被 Excel、预览器或 OneDrive 同步占用，直接覆盖可能失败。
    这里会短暂重试；如果仍失败且旧文件已存在，则保留旧文件，让主流程继续运行。
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = None

    for _ in range(3):
        try:
            df.to_csv(output_path, index=False)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(1)

    if output_path.exists():
        print(f"提示：{output_path} 当前可能被占用，保留已有文件并继续运行。")
        return

    raise last_error


def run_deep_experiments(input_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    """运行 LSTM 和 GRU 实验。"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test = load_scaled_data(input_dir)
    input_dim = X_train.shape[-1]

    model_results = []
    for model_name in ("lstm", "gru"):
        print(f"开始训练 {model_name.upper()}...")
        result = train_model(
            model_name,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            input_dim,
            output_dir,
        )
        model_results.append(result)

    metrics_df = pd.DataFrame([row for item in model_results for row in item["metrics_rows"]])
    predictions_df = pd.concat([item["predictions_df"] for item in model_results], ignore_index=True)
    training_log_df = pd.DataFrame([row for item in model_results for row in item["training_logs"]])

    metrics_path = output_dir / "deep_metrics.csv"
    predictions_path = output_dir / "deep_predictions.csv"
    training_log_path = output_dir / "deep_training_log.csv"

    _safe_to_csv(metrics_df, metrics_path)
    _safe_to_csv(predictions_df, predictions_path)
    _safe_to_csv(training_log_df, training_log_path)
    report_path = _write_deep_report(metrics_df, model_results, output_dir)

    print(f"深度学习指标已保存到：{metrics_path}")
    print(f"深度学习预测结果已保存到：{predictions_path}")
    print(f"深度学习训练日志已保存到：{training_log_path}")
    print(f"深度学习报告已保存到：{report_path}")
    return metrics_df
