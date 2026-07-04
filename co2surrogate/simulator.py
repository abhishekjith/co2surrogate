"""
simulator.py

Physics simulator for CO2 underground storage.

Simulates the advance of a CO2 plume front through porous rock
using Darcy's Law, computed with explicit time-stepping the way
real reservoir simulators work (in simplified 1D form).

Units:
    permeability : millidarcy (mD)
    pressure     : megapascal (MPa)
    thickness    : metres (m)
    viscosity    : pascal-seconds (Pa s)
    output       : plume spread distance in metres
"""

MILLIDARCY_TO_M2 = 9.869233e-16   # 1 mD in square metres
MPA_TO_PA = 1.0e6                 # 1 MPa in pascals


def simulate(permeability, pressure, thickness,
             viscosity=6.0e-5, porosity=0.2,
             injection_days=365, steps_per_day=200):
    """
    Simulate CO2 plume spread using time-stepped Darcy flow.

    Parameters
    ----------
    permeability : float
        Rock permeability in millidarcy (mD).
    pressure : float
        Injection overpressure in MPa.
    thickness : float
        Reservoir layer thickness in metres.
    viscosity : float
        CO2 viscosity in Pa s (default 6e-5, supercritical CO2).
    porosity : float
        Rock porosity, fraction of void space (default 0.2).
    injection_days : int
        Duration of injection period in days.
    steps_per_day : int
        Number of small time steps per day.

    Returns
    -------
    float
        Distance the CO2 front has advanced, in metres.
    """
    # Convert to SI units
    k = permeability * MILLIDARCY_TO_M2      # m^2
    dp = pressure * MPA_TO_PA                # Pa

    dt = 86400.0 / steps_per_day             # seconds per step
    n_steps = injection_days * steps_per_day

    # Start the front a small distance from the well
    front = 0.1                              # metres

    for _ in range(n_steps):
        # Darcy velocity: pressure gradient weakens as the
        # front moves further from the injection well
        gradient = dp / front
        velocity = (k / (viscosity * porosity)) * gradient

        # Thicker layers spread the injected volume less far
        front += velocity * dt * (10.0 / thickness)

    return front


if __name__ == "__main__":
    result = simulate(permeability=100, pressure=20, thickness=50)
    print("CO2 plume spread:", round(result, 2), "metres")