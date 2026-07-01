"""
sampler.py

Data generator for the CO2 surrogate model.
Runs the physics simulator many times with different random
inputs to build a training dataset, saved as a CSV file.
"""

import numpy as np
import pandas as pd

from co2surrogate.simulator import simulate


def generate_dataset(n_samples=500, seed=42):
    """
    Generate a training dataset by running the simulator
    n_samples times with random inputs.

    Parameters
    ----------
    n_samples : int
        Number of simulator runs (rows in the dataset).
    seed : int
        Random seed, so the dataset is reproducible.

    Returns
    -------
    pandas.DataFrame
        Table with input columns and the CO2 spread output.
    """
    rng = np.random.default_rng(seed)

    rows = []
    for _ in range(n_samples):
        permeability = rng.uniform(0.1, 1.0)
        pressure = rng.uniform(50, 200)
        thickness = rng.uniform(10, 100)

        spread = simulate(permeability, pressure, thickness)

        rows.append({
            "permeability": permeability,
            "pressure": pressure,
            "thickness": thickness,
            "co2_spread": spread,
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("dataset.csv", index=False)
    print("Dataset created with", len(data), "rows")
    print(data.head())