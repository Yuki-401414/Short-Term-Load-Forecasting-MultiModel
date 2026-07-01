"""Model evaluation and result visualization.

本模块整合传统机器学习和深度学习结果，生成统一指标表和展示用图片。
图表标题和坐标轴使用英文，避免中文字体乱码。
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def _safe_to_csv(df: pd.DataFrame, output_path: Path) -> None:
    """保存 CSV，兼容 Windows/OneDrive 偶发文件占用。"""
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


def _safe_write_text(output_path: Path, text: str) -> None:
    """保存文本报告，兼容 Windows/OneDrive 偶发文件占用。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = None

    for _ in range(3):
        try:
            output_path.write_text(text, encoding="utf-8")
            return
        except PermissionError as error:
            last_error = error
            time.sleep(1)

    if output_path.exists():
        print(f"提示：{output_path} 当前可能被占用，保留已有文件并继续运行。")
        return

    raise last_error


def load_all_metrics(results_dir: str | Path) -> pd.DataFrame:
    """读取并合并所有模型指标。"""
    results_dir = Path(results_dir)
    return merge_metrics(results_dir / "ml_metrics.csv", results_dir / "deep_metrics.csv")


def load_all_predictions(results_dir: str | Path) -> pd.DataFrame:
    """读取并合并所有模型预测结果。"""
    results_dir = Path(results_dir)
    prediction_frames = []

    for file_name in ("ml_predictions.csv", "deep_predictions.csv"):
        file_path = results_dir / file_name
        if file_path.exists():
            prediction_frames.append(pd.read_csv(file_path))

    if not prediction_frames:
        raise FileNotFoundError("未找到 ml_predictions.csv 或 deep_predictions.csv，无法绘制预测曲线。")

    return pd.concat(prediction_frames, ignore_index=True)


def merge_metrics(ml_metrics_path: str | Path, deep_metrics_path: str | Path) -> pd.DataFrame:
    """合并传统机器学习和深度学习指标表。"""
    metric_frames = []

    ml_metrics_path = Path(ml_metrics_path)
    deep_metrics_path = Path(deep_metrics_path)

    if ml_metrics_path.exists():
        ml_metrics = pd.read_csv(ml_metrics_path)
        ml_metrics["model_type"] = "ML"
        metric_frames.append(ml_metrics)

    if deep_metrics_path.exists():
        deep_metrics = pd.read_csv(deep_metrics_path)
        deep_metrics["model_type"] = "Deep Learning"
        metric_frames.append(deep_metrics)

    if not metric_frames:
        raise FileNotFoundError("未找到 ml_metrics.csv 或 deep_metrics.csv，无法合并指标。")

    metrics_df = pd.concat(metric_frames, ignore_index=True)
    return metrics_df


def plot_model_mape_comparison(metrics_df: pd.DataFrame, save_path: str | Path) -> None:
    """绘制测试集 MAPE 对比图，数值越小越好。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    test_metrics = metrics_df[metrics_df["split"] == "test"].sort_values("MAPE")

    plt.figure(figsize=(11, 5))
    plt.bar(test_metrics["model"], test_metrics["MAPE"])
    plt.title("Test MAPE Comparison")
    plt.xlabel("Model")
    plt.ylabel("MAPE (%)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_rmse_comparison(metrics_df: pd.DataFrame, save_path: str | Path) -> None:
    """绘制测试集 RMSE 对比图，数值越小越好。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    test_metrics = metrics_df[metrics_df["split"] == "test"].sort_values("RMSE")

    plt.figure(figsize=(11, 5))
    plt.bar(test_metrics["model"], test_metrics["RMSE"])
    plt.title("Test RMSE Comparison")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_prediction_curve(
    y_true,
    y_pred,
    model_name: str,
    save_path: str | Path,
    n_points: int = 500,
) -> None:
    """绘制最佳模型前 n_points 个测试样本的真实值和预测值曲线。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_true = pd.Series(y_true).head(n_points)
    y_pred = pd.Series(y_pred).head(n_points)

    plt.figure(figsize=(14, 5))
    plt.plot(y_true.values, label="Actual", linewidth=1.2)
    plt.plot(y_pred.values, label="Predicted", linewidth=1.2)
    plt.title(f"Prediction Curve - {model_name}")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Load")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_error_distribution(y_true, y_pred, model_name: str, save_path: str | Path) -> None:
    """绘制最佳模型误差分布，误差定义为 y_pred - y_true。"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    errors = pd.Series(y_pred) - pd.Series(y_true)

    plt.figure(figsize=(10, 5))
    plt.hist(errors, bins=50, edgecolor="black", alpha=0.75)
    plt.title(f"Error Distribution - {model_name}")
    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_loss(training_log_path: str | Path, save_path: str | Path) -> bool:
    """绘制 LSTM 和 GRU 的训练 loss / 验证 loss 曲线。

    Returns:
        如果训练日志存在并成功绘图，返回 True；否则返回 False。
    """
    training_log_path = Path(training_log_path)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not training_log_path.exists():
        return False

    training_log = pd.read_csv(training_log_path)
    if training_log.empty:
        return False

    plt.figure(figsize=(12, 5))
    for model_name, group in training_log.groupby("model"):
        plt.plot(group["epoch"], group["train_loss"], label=f"{model_name} Train Loss")
        plt.plot(group["epoch"], group["val_loss"], linestyle="--", label=f"{model_name} Val Loss")

    plt.title("Deep Learning Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return True


def _write_final_report(
    metrics_df: pd.DataFrame,
    best_model: str,
    best_mape: float,
    generated_figures: list[Path],
    output_path: Path,
) -> None:
    """生成最终模型评价报告。"""
    project_dir = output_path.resolve().parent.parent
    test_metrics = metrics_df[metrics_df["split"] == "test"].sort_values("MAPE")
    deep_rows = test_metrics[test_metrics["model_type"] == "Deep Learning"]
    ml_rows = test_metrics[test_metrics["model_type"] == "ML"]

    explanation = []
    if not deep_rows.empty and not ml_rows.empty:
        best_deep_mape = deep_rows["MAPE"].min()
        best_ml_mape = ml_rows["MAPE"].min()
        if best_deep_mape < best_ml_mape:
            explanation.append("The best deep learning model outperforms the best traditional ML model by test MAPE.")
        else:
            explanation.append("The best traditional ML model outperforms the deep learning models by test MAPE.")

    explanation.append(
        "The error distribution figure helps check whether prediction errors are centered near zero and whether large errors appear in certain high-load periods."
    )

    lines = [
        "Final Evaluation Report",
        "=" * 80,
        f"Compared models: {sorted(metrics_df['model'].unique().tolist())}",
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
            f"Best model: {best_model}",
            f"Best model test MAPE: {best_mape:.4f}",
            "",
            "[Generated Figures]",
        ]
    )

    for figure_path in generated_figures:
        try:
            figure_path = figure_path.resolve().relative_to(project_dir)
        except ValueError:
            pass
        lines.append(str(figure_path))

    lines.extend(["", "[Simple Interpretation]"])
    lines.extend(explanation)
    lines.append("")

    _safe_write_text(output_path, "\n".join(lines))


def build_result_visualizations(results_dir: str | Path, figures_dir: str | Path) -> pd.DataFrame:
    """生成统一指标表、结果图片和最终评价报告。"""
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = load_all_metrics(results_dir)
    metrics_path = results_dir / "all_model_metrics.csv"
    _safe_to_csv(metrics_df, metrics_path)

    test_metrics = metrics_df[metrics_df["split"] == "test"].copy()
    best_row = test_metrics.loc[test_metrics["MAPE"].idxmin()]
    best_model = best_row["model"]
    best_mape = float(best_row["MAPE"])

    predictions_df = load_all_predictions(results_dir)
    best_predictions = predictions_df[
        (predictions_df["model"] == best_model) & (predictions_df["split"] == "test")
    ].sort_values("sample_index")

    if best_predictions.empty:
        raise ValueError(f"未找到最佳模型 {best_model} 的测试集预测结果。")

    generated_figures = [
        figures_dir / "model_mape_comparison.png",
        figures_dir / "model_rmse_comparison.png",
        figures_dir / "best_model_prediction_curve.png",
        figures_dir / "best_model_error_distribution.png",
    ]

    plot_model_mape_comparison(metrics_df, generated_figures[0])
    plot_model_rmse_comparison(metrics_df, generated_figures[1])
    plot_prediction_curve(
        best_predictions["y_true"],
        best_predictions["y_pred"],
        best_model,
        generated_figures[2],
        n_points=500,
    )
    plot_error_distribution(
        best_predictions["y_true"],
        best_predictions["y_pred"],
        best_model,
        generated_figures[3],
    )

    training_loss_path = figures_dir / "deep_training_loss.png"
    has_training_loss = plot_training_loss(results_dir / "deep_training_log.csv", training_loss_path)
    if has_training_loss:
        generated_figures.append(training_loss_path)

    _write_final_report(
        metrics_df,
        best_model,
        best_mape,
        generated_figures,
        results_dir / "final_evaluation_report.txt",
    )

    print(f"统一模型指标表已保存到：{metrics_path}")
    print(f"最终评价报告已保存到：{results_dir / 'final_evaluation_report.txt'}")
    print(f"结果可视化图片已保存到：{figures_dir}")
    return metrics_df
