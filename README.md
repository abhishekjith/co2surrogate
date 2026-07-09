# co2surrogate

Surrogate modelling for CO2 underground storage simulation.

A Python package that demonstrates the complete surrogate
modelling workflow: a physics-based simulator of CO2 plume
spread is replaced by a fast Gaussian Process model, trained
on simulator-generated data and validated on unseen test cases.

Developed as an individual project for the Sustainable Computational Engineering course, RWTH Aachen University,
Summer Semester 2026.

## The problem

Simulating how injected CO2 spreads through underground rock is
computationally expensive. Industrial reservoir simulators take
hours per run, but engineering workflows (site screening,
sensitivity analysis, uncertainty quantification) require
thousands of runs. Surrogate modelling solves this: run the
expensive simulator a limited number of times, train a fast
machine-learning model on the results, and use the fast model
instead.

## What the package does

| Module          | Role                                          |
| --------------- | --------------------------------------------- |
| `simulator.py`  | 1D time-stepping physics model (Darcy's Law), realistic reservoir units |
| `sampler.py`    | Runs the simulator to generate a reproducible training dataset |
| `surrogate.py`  | Gaussian Process regression model (scikit-learn) |
| `validator.py`  | Accuracy + speed benchmarking, Sobol sensitivity analysis (SALib) |
| `visualizer.py` | Publication-ready figures (matplotlib)        |

## Key results

- **Mean prediction error: 0.05 %** on 200 unseen test cases
- - **Worst-case error: 3.4 %** across all test cases
- **Speedup: roughly 25-90x** over the time-stepping simulator
- **Sensitivity:** plume spread driven by permeability (~41 %)
  and layer thickness (~41 %); injection pressure minor (~8 %)

## Installation

```bash
git clone <repository-url>
cd co2surrogate
pip install -e .
```

## Usage

```bash
python co2surrogate/sampler.py      # generate the dataset
python co2surrogate/validator.py    # validate + sensitivity
python co2surrogate/visualizer.py   # create figures
pytest                              # run the test suite
```

## Limitations

The simulator is a deliberately simplified 1D model. It uses
realistic parameter ranges and a time-stepping scheme, but it is
not calibrated to any real site and does not replace industrial
reservoir simulators. The purpose of the package is to
demonstrate the surrogate methodology, which transfers directly
to more complex simulators.

## Author

Abhishek Krishna Adathuveettil Mani
MSc Computational Geology and Geophysics, RWTH Aachen University