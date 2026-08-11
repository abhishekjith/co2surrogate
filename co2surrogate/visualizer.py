"""
visualizer.py

Creates plots showing the dataset and the surrogate's
performance. Figures are saved as PNG files for use in
reports and presentations.
"""

import matplotlib
matplotlib.use("Agg")   # save files without opening windows

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from co2surrogate.surrogate import SurrogateModel


def plot_dataset(data, filename="fig_dataset.png"):
    """Show how the samples cover the input space."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    inputs = ["permeability", "pressure", "thickness"]
    units = ["millidarcy", "MPa", "m"]

    for ax, name, unit in zip(axes, inputs, units):
        ax.scatter(data[name], data["co2_spread"],
                   s=8, alpha=0.5, color="teal")
        ax.set_xlabel(f"{name} ({unit})")
        ax.set_ylabel("CO2 spread (m)")
        ax.set_title(f"Spread vs {name}")

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print("Saved:", filename)


def plot_prediction_vs_truth(y_true, y_pred,
                             filename="fig_pred_vs_truth.png"):
    """Scatter plot: surrogate prediction vs simulator truth."""
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_true, y_pred, s=12, alpha=0.6, color="teal")

    # Diagonal line = perfect prediction
    lims = [min(y_true.min(), y_pred.min()),
            max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")

    ax.set_xlabel("Simulator (true) CO2 spread (m)")
    ax.set_ylabel("Surrogate predicted CO2 spread (m)")
    ax.set_title("Surrogate vs Simulator on unseen test data")
    ax.legend()

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print("Saved:", filename)


def plot_error_distribution(y_true, y_pred,
                            filename="fig_errors.png"):
    """Histogram of percentage errors on the test set."""
    errors = abs(y_pred - y_true) / y_true * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(errors, bins=30, color="teal", alpha=0.8)
    ax.axvline(5.0, color="red", linestyle="--",
               label="5% reference")
    ax.set_xlabel("Prediction error (%)")
    ax.set_ylabel("Number of test samples")
    ax.set_title("Error distribution on unseen test data")
    ax.legend()

    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print("Saved:", filename)


if __name__ == "__main__":
    # Load data, train surrogate, predict test set
    data = pd.read_csv("dataset.csv")
    train_data, test_data = train_test_split(
        data, test_size=0.2, random_state=42
    )

    surrogate = SurrogateModel()
    surrogate.train(train_data)

    X_test = test_data[["permeability", "pressure", "thickness"]]
    y_true = test_data["co2_spread"].to_numpy()
    y_pred, _ = surrogate.predict(X_test)

    # Make all three figures
    plot_dataset(data)
    plot_prediction_vs_truth(y_true, y_pred)
    plot_error_distribution(y_true, y_pred)

    print("All figures created!")