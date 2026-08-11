"""
sampler.py

Data generator for the CO2 surrogate model.
Runs the physics simulator many times with different random
inputs to build a training dataset, saved as a CSV file.

Parameter ranges reflect realistic CO2 storage conditions:
    permeability : 10 - 1000 millidarcy (typical storage rocks)
    pressure     : 10 - 30 MPa (typical injection overpressure)
    thickness    : 10 - 100 metres (typical reservoir layers)
    Ranges follow screening criteria in Chadwick et al. (2008),
Best Practice for the Storage of CO2 in Saline Aquifers,
British Geological Survey, Table 3.1.
"""

import numpy as np
import pandas as pd

from co2surrogate.simulator import simulate


def generate_dataset(n_samples=1000, seed=42):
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
    for i in range(n_samples):
        permeability = rng.uniform(10, 1000)   # millidarcy
        pressure = rng.uniform(10, 30)         # MPa
        thickness = rng.uniform(10, 100)       # metres

        spread = simulate(permeability, pressure, thickness)

        rows.append({
            "permeability": permeability,
            "pressure": pressure,
            "thickness": thickness,
            "co2_spread": spread,
        })

        # Progress update every 50 runs, since runs are slower now
        if (i + 1) % 50 == 0:
            print(f"Completed {i + 1} / {n_samples} simulations...")

    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = generate_dataset()
    data.to_csv("dataset.csv", index=False)
    print("Dataset created with", len(data), "rows")
    print(data.head())