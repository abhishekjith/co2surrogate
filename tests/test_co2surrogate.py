"""
Tests for the co2surrogate package.

Run with:  pytest
"""

import pandas as pd

from co2surrogate.simulator import simulate
from co2surrogate.sampler import generate_dataset
from co2surrogate.surrogate import SurrogateModel


def test_simulator_returns_positive():
    """CO2 spread must always be a positive distance."""
    result = simulate(permeability=100, pressure=20, thickness=50)
    assert result > 0


def test_simulator_pressure_effect():
    """More injection pressure must give more spread."""
    low = simulate(permeability=100, pressure=10, thickness=50)
    high = simulate(permeability=100, pressure=30, thickness=50)
    assert high > low


def test_simulator_permeability_effect():
    """More permeable rock must give more spread."""
    low = simulate(permeability=50, pressure=20, thickness=50)
    high = simulate(permeability=500, pressure=20, thickness=50)
    assert high > low


def test_sampler_shape_and_reproducibility():
    """Sampler must give the requested rows, correct columns,
    and identical data for the same seed."""
    data1 = generate_dataset(n_samples=10, seed=1)
    data2 = generate_dataset(n_samples=10, seed=1)

    assert len(data1) == 10
    assert list(data1.columns) == [
        "permeability", "pressure", "thickness", "co2_spread"
    ]
    assert data1.equals(data2)


def test_surrogate_learns():
    """A surrogate trained on a small dataset must predict a
    training point reasonably well (sanity check)."""
    data = generate_dataset(n_samples=30, seed=2)

    surrogate = SurrogateModel()
    surrogate.train(data)

    X = data[["permeability", "pressure", "thickness"]].iloc[[0]]
    true_value = data["co2_spread"].iloc[0]
    prediction, _ = surrogate.predict(X)

    relative_error = abs(prediction[0] - true_value) / true_value
    assert relative_error < 0.10