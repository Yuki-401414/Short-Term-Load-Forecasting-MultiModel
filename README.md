# STLF-MultiModel-Forecasting

Short-term electric load forecasting pipeline using historical load data, weather data, time-based features, traditional machine learning models, and recurrent deep learning models.

## Project Background

Short-term load forecasting is an important task in power system operation, demand planning, and energy management. This project builds an end-to-end forecasting workflow that starts from raw CSV files and produces cleaned data, engineered features, model-ready sequences, trained models, evaluation reports, and visualization figures.

The goal is not to propose a new algorithm, but to implement a complete and reproducible machine learning pipeline suitable for portfolio and interview discussion.

## Dataset

The project uses two raw CSV files under `data/raw/`:

- `consumption.csv`: historical electric load data
- `weather.csv`: weather variables such as temperature, precipitation, irradiance, cloud cover, and air density

The pipeline automatically detects timestamp columns, sorts records by time, handles missing values, and merges load and weather data by timestamp.

## Project Pipeline

The main pipeline is executed by `main.py`:

1. Load raw data
2. Visualize raw load data
3. Clean data
4. Build time, lag, rolling, and cyclical features
5. Build sequence samples with `lookback=24` and `horizon=1`
6. Split train/validation/test sets in chronological order
7. Scale input features using a scaler fitted only on the training set
8. Train traditional machine learning models
9. Train LSTM and GRU models
10. Evaluate all models and generate comparison figures

## Feature Engineering

The engineered features include:

- Time features: `hour`, `dayofweek`, `month`, `is_weekend`
- Cyclical encodings: `hour_sin`, `hour_cos`, `dayofweek_sin`, `dayofweek_cos`, `month_sin`, `month_cos`
- Lag features: `lag_1`, `lag_24`, `lag_168`
- Rolling statistics: `rolling_mean_24`, `rolling_std_24`, `rolling_mean_168`, `rolling_std_168`
- Weather variables from the raw weather dataset

The sequence dataset uses the previous 24 hourly steps to predict the next-hour load.

## Models

The project compares several model families:

- Persistence baseline
- Linear Regression
- Random Forest
- Gradient Boosting
- LSTM
- GRU

Traditional machine learning models use flattened sequence features, while LSTM and GRU use the original three-dimensional sequence input.

## Evaluation Metrics

Models are evaluated with:

- MAE: Mean Absolute Error
- RMSE: Root Mean Squared Error
- MAPE: Mean Absolute Percentage Error

The best model is selected by the lowest test-set MAPE.

## Results

The unified result table is saved at:

```text
results/all_model_metrics.csv
```

Current best model by test MAPE:

| Model | Test MAE | Test RMSE | Test MAPE |
|---|---:|---:|---:|
| Random Forest | 191.8481 | 271.3351 | 0.6965% |

Result figures:

![Model MAPE Comparison](results/figures/model_mape_comparison.png)

![Best Model Prediction Curve](results/figures/best_model_prediction_curve.png)

Additional figures are available in `results/figures/`, including RMSE comparison, error distribution, raw load visualization, and deep learning training loss.

## How to Run

Python 3.10 is recommended.

```bash
pip install -r requirements.txt
python main.py
```

The full pipeline regenerates processed data, model outputs, reports, and figures.

## Project Structure

```text
STLF-MultiModel-Forecasting/
|-- data/
|   |-- raw/
|   `-- processed/
|-- models/
|   |-- deep/
|   `-- ml/
|-- notebooks/
|-- results/
|   `-- figures/
|-- src/
|   |-- models/
|   |-- dataset.py
|   |-- features.py
|   |-- metrics.py
|   |-- plot_results.py
|   |-- preprocess.py
|   |-- scaling.py
|   |-- split_data.py
|   |-- train_deep.py
|   |-- train_ml.py
|   `-- visualize.py
|-- main.py
|-- README.md
|-- requirements.txt
|-- project_summary.md
`-- .gitignore
```

## Future Improvements

- Add holiday and calendar-event features
- Tune hyperparameters with time-series validation
- Add probabilistic forecasting intervals
- Add model inference scripts for new data
- Track experiments with a lightweight experiment log
- Improve deep learning models with more careful architecture and training settings
