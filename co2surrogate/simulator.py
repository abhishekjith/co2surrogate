"""
simulator.py

Physics simulator for CO2 underground storage.
Uses a simplified 1D form of Darcy's Law to estimate
how far an injected CO2 plume spreads through porous rock.
"""


def simulate(permeability, pressure, thickness, viscosity=0.06):
    """
    Estimate CO2 plume spread distance using Darcy's Law (1D).
    """
    spread = (permeability * pressure * thickness) / viscosity
    return spread


if __name__ == "__main__":
    result = simulate(permeability=0.5, pressure=100, thickness=50)
    print("CO2 spread distance:", result)