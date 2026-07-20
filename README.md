# Time Series Forecasting — Household Electric Power Consumption

> **Course:** ISE 487 — Predictive Analytics Techniques
> **Dataset:** [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

A complete time-series forecasting workflow applied to ~4 years of per-minute household electricity readings. Four models are built, tuned, and compared:

| Model | Type | Key Strength |
|---|---|---|
| **ARIMA** | Statistical | Grid-searched (p, d, q) modeling linear trends and temporal dependencies |
| **Exponential Smoothing** | Statistical | Holt-Winters with auto-selected trend/seasonal spec |
| **Simple RNN** | Deep learning | Direct multi-step output (no recursive error accumulation) |
| **LSTM** | Deep learning | Gated memory + grid-searched hyperparameters |

---

## Repository Structure

Following best project structure and GitHub repository practices:

```
Predictive Analytics Techniques/
├── .gitignore
├── README.md                              # Project documentation
├── requirements.txt                       # Python dependencies
├── data/
│   ├── .gitkeep
│   └── household_power_consumption.txt    # Raw dataset (Gitignored, ~127 MB)
├── notebooks/
│   └── ISE487_Time_Series_Forecasting.ipynb # Main Jupyter Notebook
└── reports/
    └── final_time_series_project_report.tex # LaTeX academic report file
```

---

## Dataset Setup

> ⚠️ The raw dataset (`household_power_consumption.txt`, ~127 MB) is **not included** in this repository because it exceeds GitHub's file-size limit. The notebook will search standard directory trees and attempt to download it automatically, or you can place it manually.

### Option A — Automatic download (recommended)

The notebook auto-downloads the file on first run via **KaggleHub** (preferred) or the **UCI archive** (fallback). No manual steps needed beyond having the packages installed.

To use KaggleHub you need a Kaggle account and API token:

```bash
# One-time setup — creates ~/.kaggle/kaggle.json
pip install kaggle
kaggle --version   # verify
```

Then just run the notebook; it handles the rest.

### Option B — Manual download

1. Download from Kaggle: https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set
   **or** from UCI: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
2. Extract the zip and place `household_power_consumption.txt` inside the `data/` directory (or beside the notebook).

---

## Setup & Running

### 1. Create a Python environment

Since TensorFlow doesn't yet support newer Python versions (such as Python 3.14), Python **3.12** is recommended.

You can create a local virtual environment:

```bash
# Create virtual environment
py -3.12 -m venv .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt ipykernel scipy
```

### 3. Register the kernel (for Jupyter)

```bash
python -m ipykernel install --user --name=predictive-analytics-3.12 --display-name="Python 3.12 (Predictive Analytics)"
```

### 4. Run the notebook

Open Jupyter Notebook or your IDE (e.g. VS Code), load `notebooks/ISE487_Time_Series_Forecasting.ipynb`, and select the **Python 3.12 (Predictive Analytics)** kernel to run the cells.

---

## Notebook Sections

| # | Section | Description |
|---|---|---|
| 1 | Project Requirement Coverage | Requirements checklist table |
| 2 | Package Setup | Optional `%pip install` cell |
| 3 | Imports & Settings | All libraries + global constants |
| 4 | Loading the Dataset | Auto-download logic with fallback paths |
| 5 | Dataset Description | Raw structure, column meanings |
| 6 | Cleaning & Preprocessing | Missing values, datetime index, daily resampling |
| 7 | Exploratory Data Analysis | Time plots, rolling averages, monthly/hourly heatmaps |
| 8 | Decomposition & Stationarity | STL decomposition, ACF/PACF, ADF test |
| 9 | Train/Test Split | Chronological 80/20 split |
| 10 | ARIMA | Grid search over (p,d,q), residual diagnostics |
| 11 | Exponential Smoothing | SES, Holt, Holt-Winters; AIC-selected best model |
| 12 | Simple RNN | Direct multi-step forecasting with MinMax-scaled windows |
| 13 | LSTM | Hyperparameter grid search; direct multi-step output |
| 14 | Model Comparison | MAE, MSE, RMSE, MAPE comparison table |
| 15 | Forecast Plots | Individual and combined forecast visualisations |
| 16 | Results Discussion | Strengths/weaknesses, model recommendations |
| 17 | Conclusion | Real-world applicability and extensions |

---

## Key Design Decisions

- **Daily resampling** — per-minute data is summed to daily totals, reducing noise while preserving weekly seasonality.
- **No data leakage** — the MinMaxScaler is fitted only on the non-validation portion of the training set.
- **Direct multi-step forecasting** — RNN and LSTM models use a `Dense(forecast_horizon)` output layer, predicting all test-period steps in one forward pass. This avoids the recursive error accumulation that causes flat-line forecasts.
- **Shuffled sequence windows** — since each 30-day window is an i.e.d. sample, shuffling the training batches improves generalisation.

---

## Requirements

- Python 3.12
- See [`requirements.txt`](requirements.txt) for the full package list.

---

## License

This project is released for academic and portfolio purposes.
Dataset credit: Georges Hebrail & Alice Berard, UCI Machine Learning Repository.
