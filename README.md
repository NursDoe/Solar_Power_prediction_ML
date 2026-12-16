# Short-Term Photovoltaic Power Forecasting Pipeline

A reproducible Python pipeline for 15-minute-ahead photovoltaic (PV) AC power forecasting. It preprocesses the raw measurement files, creates three aligned feature experiments (A, B, and C), tunes five regression models, trains the selected models, evaluates them on a chronological holdout set, and exports metrics, prediction tables, and figures.

The pipeline compares two training-data regimes:

- **Full-day training:** all eligible training observations are used.
- **Daytime-only training:** only training observations classified as daytime are used.

The final evaluation covers three configurations: full-day-trained models evaluated over the full test set, full-day-trained models evaluated over daytime test observations, and daytime-trained models evaluated over daytime test observations.

---

## 1. Project structure

```text
pv_pipeline/
├── README.md
├── run_pipeline.py              # Runs preprocessing, tuning/training, and evaluation
├── preprocess.py                # Builds the aligned A/B/C datasets and time split
├── best_models.py               # Hyperparameter tuning, final fitting, and model saving
├── tuning_utils.py              # Shared chronological CV and Optuna utilities
├── linear_regression.py         # Ridge and Lasso
├── svr.py                       # RBF Support Vector Regression
├── random_forest.py             # Random Forest regression
├── ann.py                       # ANN/MLP tuning with epoch-level pruning
├── main.py                      # Loads saved models and evaluates the test set
├── evaluation/
│   ├── __init__.py
│   └── evaluation.py            # MAE, RMSE, and R² calculation
└── visualization/
    ├── __init__.py
    └── visualization.py         # Heatmaps and metric comparison plots
```

The raw CSV files are not included in this code directory. Place them in the `data/` directory as described below.

## 2. Requirements and installation

Use Python 3.10 or newer. From the project root, create and activate a virtual environment.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn optuna joblib matplotlib threadpoolctl
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn optuna joblib matplotlib threadpoolctl
```

## 3. Input data

Create a `data/` folder in the project root and put the three original CSV files in it. The filenames and source columns expected by `preprocess.py` are:

| File | Source data used |
|---|---|
| `2107_meter_15m_data.csv` | Revenue-grade AC power measurement |
| `2107_irradiance_data.csv` | Plane-of-array (POA) irradiance |
| `2107_environment_data.csv` | Ambient temperature, wind speed, and wind direction |

The script expects the original source column names defined in `preprocess.py`. Do not rename those columns unless the mapping in that script is updated as well.

### Measurement units

The preprocessing defaults are explicit assumptions and must match the units in the source files:

| Quantity | Default source unit | Internal unit |
|---|---:|---:|
| Ambient temperature | °F | °C |
| Wind speed | mph | m/s |
| AC meter output | kW | kW |
| POA irradiance | W/m² | W/m² |

If the source metadata confirms different units, override the defaults using the command-line options shown in Section 4. In particular, `--meter-unit kWh` tells the script to interpret each meter value as energy accumulated over a 15-minute interval and multiply it by four to obtain average kW. Do not use this option for a cumulative energy register or for values that are already power in kW.

## 4. Run the complete pipeline

From the project root, with the virtual environment active and the raw files in `data/`, run:

```bash
python run_pipeline.py
```

This performs the following stages in order:

1. Reads and aligns the raw measurement files.
2. Creates the processed A, B, and C datasets and saves the chronological train/test partition.
3. Tunes and trains all five model families for each experiment under both training regimes.
4. Loads the saved models and evaluates the three test configurations.
5. Exports prediction CSV files, a metrics table, and figures.

The default study window is **2018-12-01 inclusive to 2023-12-01 exclusive**. The actual final observation depends on the timestamps available in the raw files.

### Useful run options

```bash
# Reuse already-preprocessed datasets, but retrain all models and evaluate
python run_pipeline.py --skip-preprocessing

# Reuse the existing processed datasets and saved models; evaluate only
python run_pipeline.py --skip-preprocessing --skip-training

# Run without generating figures
python run_pipeline.py --no-plots

# Override the study window
python run_pipeline.py --start 2018-12-01 --end 2023-12-01

# Example: source temperature is already °C and wind speed is already m/s
python run_pipeline.py --temperature-unit C --wind-unit m/s --meter-unit kW
```

`--skip-preprocessing` requires the processed CSV files and `partition_metadata.json` to exist. `--skip-training` requires compatible trained-model files to exist in the selected output directory. The evaluation stage checks the processed-dataset fingerprint stored with each model and stops if the data have changed since training.

## 5. Feature experiments

All three experiments use the same aligned observation timestamps so that their results can be compared on the same test observations.

| Experiment | Input features | Purpose |
|---|---|---|
| **A** | Current AC power and current POA irradiance | Baseline feature set |
| **B** | Experiment A features plus ambient temperature, wind speed, and wind-direction sine/cosine components | Tests the contribution of meteorological variables |
| **C** | Experiment A features plus AC power and POA irradiance lags at 15, 30, and 45 minutes | Tests the contribution of recent historical measurements |

The target is AC power 15 minutes after the feature timestamp. The timestamp columns are retained for alignment and validation, but are not passed to the regressors as predictive features.

## 6. Preprocessing and data partitioning

The preprocessing procedure is implemented in `preprocess.py`.

- Measurements are aligned using their timestamps. Weather and irradiance values are joined at the exact meter timestamp; no nearest-time matching is performed.
- Historical features in Experiment C are constructed by timestamp shifts of 15, 30, and 45 minutes.
- The target is the AC power measurement at `measured_on + 15 minutes`.
- Missing and non-finite required values are not forward-filled or back-filled. Rows without all required values are removed.
- The three experiment datasets are restricted to their common set of valid timestamps. This prevents a change in sample availability from being mistaken for a feature-set effect.
- The common observations are split chronologically. The nominal split point is at 70% of the common timestamp sequence; later observations form the 30% test period.
- Training observations whose 15-minute-ahead target reaches or crosses the test cutoff are purged. Consequently, the final training count can be slightly below exactly 70% after purging.

### Daytime definition

An observation is classified as daytime when:

```python
POA_irradiance_Wm2 > 20
```

The daytime filter is applied to the training partition only when creating a daytime-trained model. The calendar train/test partition is established first, so filtering daytime observations does not move the test boundary. Daytime evaluation then selects daytime observations from the common test partition.

The preprocessing script writes:

- `data/processed_dataset1.csv` — Experiment A
- `data/processed_dataset2.csv` — Experiment B
- `data/processed_dataset3.csv` — Experiment C
- `data/partition_metadata.json` — study window, unit assumptions, cutoff, record counts, and data summaries

## 7. Models and hyperparameter tuning

Five regression model families are evaluated:

1. Ridge Regression
2. Lasso Regression
3. Support Vector Regression with an RBF kernel
4. Random Forest Regression
5. Artificial Neural Network (MLPRegressor)

The persistence baseline is evaluated separately. It predicts the next 15-minute AC power using the current AC power measurement.

### Search budgets

The default Optuna trial budgets are:

| Model | Trials per experiment/training regime |
|---|---:|
| Ridge | 30 |
| Lasso | 30 |
| SVR | 30 |
| Random Forest | 30 |
| ANN | 30 |

There are six training configurations (A, B, and C, each trained using full-day and daytime-only data). A complete run therefore schedules **1,140 Optuna trials** across the five model families. Each trial is assessed using three chronological validation folds; ANN trials may be pruned before reaching the maximum epoch budget.

The search spaces are predefined ranges, not guarantees of a global optimum. Optuna's TPE sampler proposes configurations within those ranges. The random seed is set to 42 for reproducibility.

### Validation safeguards

- Hyperparameter selection uses training data only. The final holdout test set is not used to select parameters.
- Three expanding-window `TimeSeriesSplit` validation folds are used.
- The same calendar validation boundaries are used across experiments and across full-day/daytime training regimes.
- A 15-minute target-boundary purge prevents training labels from reaching into a validation period.
- Feature scaling is fitted within each training fold. The saved estimator includes its scaling steps, so evaluation receives the original, unscaled feature columns.
- Random Forest is trained on unscaled features.
- SVR CV training folds are deterministically subsampled to at most 20,000 rows by default. Validation folds are not subsampled, and the final SVR model is refitted using the full eligible training subset. Set `--svr-sample-limit 0` to disable CV subsampling; this can substantially increase runtime.
- ANN uses a restricted set of network architectures and epoch-level Optuna pruning. It checks validation performance every five epochs, uses early stopping based on a patience rule, and refits the selected configuration using the selected epoch count.

### Run a subset of the tuning

`best_models.py` can be run independently:

```bash
# Tune and train all models for Experiment C, full-day training
python best_models.py --dataset C --regime full

# Tune and train only SVR for Experiment C, full-day training
python best_models.py --dataset C --regime full --only svr --svr-trials 50

# Tune and train only ANN for Experiment C, daytime-only training
python best_models.py --dataset C --regime day --only ann --ann-trials 50

# Tune Ridge and Lasso together for all experiments and both training regimes
python best_models.py --dataset all --regime both --only linear
```

Available values are `--dataset A`, `B`, `C`, or `all`; `--regime full`, `day`, or `both`; and `--only linear`, `svr`, `rf`, or `ann`. The `linear` option tunes both Ridge and Lasso. A partial run overwrites the corresponding model artifacts in the selected output folder; it does not train the other model families.

## 8. Evaluation configurations and metrics

`main.py` evaluates the saved models on the chronological test partition under three configurations:

| Configuration | Model training data | Evaluation observations |
|---|---|---|
| `full_to_full` | Full-day | All test observations |
| `full_to_day` | Full-day | Daytime test observations only |
| `day_to_day` | Daytime-only | Daytime test observations only |

The study does not evaluate daytime-trained models over nighttime observations.

The reported metrics are:

- **MAE (kW):** mean absolute forecasting error.
- **RMSE (kW):** root mean squared forecasting error.
- **R²:** coefficient of determination.

Heatmap percentages represent **relative MAE improvement over the persistence baseline**, calculated as:

\[
\text{Improvement (\%)} = \frac{\text{MAE}_{\text{baseline}} - \text{MAE}_{\text{model}}}{\text{MAE}_{\text{baseline}}} \times 100
\]

MAE is reported in kW. It is **not** normalized by the rated DC capacity, and the relative-improvement percentage is not a percentage forecasting accuracy.

Run evaluation separately, without retraining, using:

```bash
python main.py
```

Optional directories can be specified with `--data-dir`, `--output-dir`, and `--results-dir`.

## 9. Output files

### Trained models

The default output directory is `optimized_models/`. It contains six configuration folders:

```text
optimized_models/
├── saved_models1/    # A, full-day trained
├── saved_models1D/   # A, daytime-only trained
├── saved_models2/    # B, full-day trained
├── saved_models2D/   # B, daytime-only trained
├── saved_models3/    # C, full-day trained
└── saved_models3D/   # C, daytime-only trained
```

Each folder contains the saved model estimators (`.pkl`), Optuna trial histories (`*_trials.csv`), best-parameter summaries (`*_params.json`), and a `configuration.json` with dataset and partition metadata. The model files are complete estimators, including preprocessing/scaling where applicable; pass raw feature columns when using them for prediction.

### Evaluation results

The default results directory is `results/` and includes:

- `metrics.csv` — one row per experiment, evaluation configuration, and model.
- `predictions_A_*.csv`, `predictions_B_*.csv`, `predictions_C_*.csv` — test timestamps, target timestamps, measured target power, persistence predictions, and model predictions.
- `evaluation_results_optimized.pkl` — metric arrays used by the plotting functions.
- `heatmap_full_to_full.png`, `heatmap_full_to_day.png`, `heatmap_day_to_day.png` — relative MAE improvement heatmaps.
- `daytime_mae_results.png`, `daytime_rmse_results.png`, `daytime_r2_results.png` — metric comparisons across the daytime evaluation configurations.

The prediction CSVs contain the held-out test observations only. They can be used to create additional actual-versus-predicted plots. The main pipeline does not automatically create a time-series actual-versus-predicted figure.

## 10. Re-running and reproducibility

- Run `python run_pipeline.py` when starting from raw CSV files and intending to regenerate the complete experiment.
- Run `python run_pipeline.py --skip-preprocessing` when the processed datasets and partition metadata are already correct but models need to be retrained.
- Run `python main.py` when the trained models already exist and only evaluation needs to be repeated.
- Use a separate `--output-dir` when testing different tuning budgets or preprocessing assumptions, so that model files from different runs are not mixed.
- If the processed datasets change, retrain the models. The evaluation script checks the stored SHA-256 dataset fingerprint and rejects a model trained against a different processed dataset.

## 11. Scope and limitations

The reported performance describes the selected PV installation, 15-minute forecasting horizon, chosen feature definitions, fixed daytime threshold, and one chronological holdout period. The three-fold chronological cross-validation supports model selection within the training period, but a single final test period does not establish performance across all future seasons, years, or other PV installations. Results should therefore be interpreted within the temporal and site-specific scope of the experiment.
