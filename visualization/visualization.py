import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def plot_prediction_timeseries(
        start_date,
        end_date,
        show_baseline=False,
        save=False):

    # Load saved predictions: Experiment C,
    # full-day trained, daytime evaluated
    df = pd.read_csv(
        "results/predictions_C_full_to_day.csv",
        parse_dates=["target_timestamp"]
    )

    # Use target timestamps, not forecasting timestamps
    df = df.set_index("target_timestamp").sort_index()

    # Select the requested period (inclusive dates)
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) + pd.Timedelta(days=1)

    df = df.loc[
        (df.index >= start) & (df.index < end)
    ]

    if df.empty:
        raise ValueError("No observations in the selected period.")

    # Restore missing timestamps without inventing values.
    # Missing observations become NaN, breaking the plotted lines.
    timestamps = pd.date_range(
        start=start,
        end=end,
        freq="15min",
        inclusive="left"
    )

    df = df.reindex(timestamps)

    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        df.index,
        df["target_power"],
        label="Actual power",
        color="black",
        linewidth=1.5
    )

    ax.plot(
        df.index,
        df["SVR"],
        label="SVR prediction",
        color="royalblue",
        linewidth=1.4,
        linestyle="--"
    )

    if show_baseline:
        ax.plot(
            df.index,
            df["Persistence Baseline"],
            label="Persistence baseline",
            color="darkorange",
            linewidth=1.2,
            linestyle=":"
        )

    ax.set_xlabel("Time")
    ax.set_ylabel("AC Power (kW)")
    ax.set_title("Actual vs Predicted Power — SVR, Experiment C")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylim(bottom=0)

    fig.autofmt_xdate()
    plt.tight_layout()

    if save:
        plt.savefig(
            "results/actual_vs_predicted_SVR_C.png",
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

def create_heatmap(context: str, results: list[list[float]], feature, models: list[str] = None, experiments: list[str] = None):
    results = np.array(results).T

    if models is None:
        models = ["Baseline", "Ridge", "Lasso", "SVR", "Random Forest", "ANN"]
    if experiments is None:
        experiments = ["A", "B1", "B2", "C"]

    if results.shape[0] != len(models):
        raise ValueError("Number of rows in results must match the number of models.")
    if results.shape[1] != len(experiments):
        raise ValueError("Number of columns in results must match the number of experiments.")

    # Calculate percentage improvement relative to Persistence
    baseline = results[0, :]
    improvement = (baseline - results) / baseline * 100

    fig, ax = plt.subplots(figsize=(7, 7))

    heatmap = ax.imshow(
        improvement,
        cmap="RdYlGn",
        aspect="auto",
        vmin=-50,
        vmax=50
    )

    # Axis labels
    ax.set_xticks(np.arange(len(experiments)))
    ax.set_xticklabels(experiments, fontsize=11)

    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels(models, fontsize=11)

    ax.set_xlabel("Feature Experiment", fontsize=12)
    ax.set_title(f"{context} - {feature}", fontsize=13, pad=12)

    # Numerical annotations
    for i in range(len(models)):
        for j in range(len(experiments)):
            ax.text(
                j, i,
                f"{improvement[i, j]:+.2f}% {f"\n({baseline[j]:.2f})" if i == 0 else ""}",
                ha="center",
                va="center",
                color="black",
                fontsize=10
            )

    # Colorbar
    cbar = fig.colorbar(heatmap, ax=ax)
    cbar.set_label("Improvement over Baseline (%)", fontsize=11)

    ax.tick_params(axis="both", length=0)
    plt.tight_layout()
    plt.show()

def create_line_graph(feature_name: str, results, model_names: list[str] = None, x_labels: list[str] = None):
    results = np.array(results)

    if model_names is None:
        model_names = ["Baseline", "Ridge", "Lasso", "SVR", "Random Forest", "ANN"]
    if x_labels is None:
        x_labels = [
                "A dataset \nFull-day model", "B1 dataset \nFull-day model", "B2 dataset \nFull-day model", "C dataset \nFull-day model",
                "A dataset \nDaytime model", "B1 dataset \nDaytime model", "B2 dataset \nDaytime model", "C dataset \nDaytime model"
            ]

    if results.shape[0] != len(model_names):
        raise ValueError("Number of rows in results must match the number of models.")
    if results.shape[1] != len(x_labels):
        raise ValueError("Number of columns in results must match the number of x_labels.")

    num_models = results.shape[0]
    # Different colors and line styles
    colors = plt.cm.tab10.colors
    line_styles = ["-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1))]

    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot each model
    for i in range(num_models):
        ax.plot(
            x_labels,
            results[i],
            label=model_names[i],
            color=colors[i],
            linestyle=line_styles[i],
            marker="o",
            linewidth=2,
            markersize=6
        )

    # Labels and title
    ax.set_title("Daytime Evaluation", fontsize=14, pad=15)
    ax.set_xlabel("Evaluation Configuration", fontsize=11)
    ax.set_ylabel(feature_name.upper(), fontsize=11)

    # Legend
    ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True
    )

    # Grid and layout
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.tick_params(axis="both", labelsize=10)

    plt.tight_layout()
    plt.show()