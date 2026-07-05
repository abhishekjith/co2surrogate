"""
validator.py

Checks that the surrogate model is accurate and fast.
Compares surrogate predictions against the true simulator
results on test data the surrogate has never seen.

Also performs Sobol sensitivity analysis to measure how much
each input parameter influences the CO2 spread prediction.
"""

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

from co2surrogate.simulator import simulate
from co2surrogate.surrogate import SurrogateModel


def validate(n_speed_runs=200):
    """
    Train the surrogate, then measure its accuracy and speed
    against the physics simulator on unseen test data.
    """
    # 1. Load data and split it the same way as in surrogate.py
    data = pd.read_csv("dataset.csv")
    train_data, test_data = train_test_split(
        data, test_size=0.2, random_state=42
    )

    # 2. Train the surrogate on the training part only
    surrogate = SurrogateModel()
    surrogate.train(train_data)

    # 3. ACCURACY: predict all unseen test rows and measure error
    X_test = test_data[["permeability", "pressure", "thickness"]]
    y_true = test_data["co2_spread"].to_numpy()

    y_pred, _ = surrogate.predict(X_test)

    percent_errors = np.abs(y_pred - y_true) / y_true * 100
    mean_error = percent_errors.mean()
    max_error = percent_errors.max()

    # 4. SPEED: time the simulator vs the surrogate
    row = X_test.iloc[[0]]

    start = time.perf_counter()
    for _ in range(n_speed_runs):
        simulate(
            row["permeability"].iloc[0],
            row["pressure"].iloc[0],
            row["thickness"].iloc[0],
        )
    simulator_time = (time.perf_counter() - start) / n_speed_runs

    start = time.perf_counter()
    for _ in range(n_speed_runs):
        surrogate.predict(row)
    surrogate_time = (time.perf_counter() - start) / n_speed_runs

    # 5. Report everything
    print("VALIDATION RESULTS")
    print("------------------")
    print(f"Test rows evaluated:    {len(test_data)}")
    print(f"Mean error:             {mean_error:.4f} %")
    print(f"Max error:              {max_error:.4f} %")
    print(f"Simulator time per run: {simulator_time:.8f} s")
    print(f"Surrogate time per run: {surrogate_time:.8f} s")

    return mean_error, max_error


def sensitivity_analysis():
    """
    Sobol sensitivity analysis: measures how much each input
    parameter influences the CO2 spread prediction.
    Uses the fast surrogate to evaluate thousands of samples.

    The surrogate is trained only on the training split, so
    the held-out test rows are never used for training
    anywhere in this module.
    """
    # Train the surrogate on the training split only
    data = pd.read_csv("dataset.csv")
    train_data, _ = train_test_split(
        data, test_size=0.2, random_state=42
    )
    surrogate = SurrogateModel()
    surrogate.train(train_data)

    # Describe the three input dials and their ranges
    problem = {
        "num_vars": 3,
        "names": ["permeability", "pressure", "thickness"],
        "bounds": [[10, 1000], [10, 30], [10, 100]],
    }

    # Generate thousands of test combinations
    param_values = sobol_sample.sample(problem, 1024)
    print(f"Evaluating {len(param_values)} parameter combinations "
          "with the surrogate...")

    # The fast surrogate answers all of them in seconds
    predictions, _ = surrogate.predict(param_values)

    # Compute how much each input drives the output
    result = sobol.analyze(problem, predictions)

    print()
    print("SENSITIVITY ANALYSIS (Sobol indices)")
    print("------------------------------------")
    for name, s1 in zip(problem["names"], result["S1"]):
        print(f"{name:15s} {s1 * 100:6.1f} % of output variance")


if __name__ == "__main__":
    validate()
    sensitivity_analysis()