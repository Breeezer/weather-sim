"""
Ein vollständiger Zeitschritt der Simulation.

Hier wird die Reihenfolge aller physikalischen und numerischen Operatoren
festgelegt. Die Reihenfolge ist nicht beliebig - sie folgt einem
klassischen Operator-Splitting-Schema:

    1. dt aus aktueller v bestimmen (CFL)
    2. v aktualisieren:
        - Auftrieb (Tp → vy)
        - Viskosität
        - Selbstadvektion
        - Randbedingungen
        - Druckprojektion (Inkompressibilität)
    3. Skalare aktualisieren:
        - Advektion (Tp, q)
        - Adiabatische Abkühlung (Tp)
        - Diffusion (Tp)
        - Strahlungsabkühlung (Tp)
        - Periodische Randbedingungen
        - Kondensation (Tp, q, c)
        - Niederschlag (c)
        - Bodenrandbedingungen
        - Wertebegrenzung

Diese Reihenfolge garantiert, dass jeder Operator auf einem konsistenten
Zustand arbeitet.
"""

import numpy as np

from . import (
    adiabatic, advection, boundary, buoyancy,
    cfl, condensation, config as cfg, diffusion,
    pressure, radiation,
)
from .state import State


def perform_step(state: State, T_BG, boden):
    """
    Führt einen Simulationsschritt aus, modifiziert state in-place.

    Args:
        state: aktueller Simulationszustand
        T_BG:  Hintergrundprofil (NY,)
        boden: Bodenprofil (NX,)

    Returns:
        dt: tatsächlich verwendeter Zeitschritt
    """
    dt = cfl.compute_dt(state.vx, state.vy)

    # --- Geschwindigkeitsupdates ---
    state.vy = buoyancy.apply_buoyancy(state.vy, state.Tp, state.q, dt)

    state.vx = diffusion.diffuse(state.vx, cfg.NU, dt)
    state.vy = diffusion.diffuse(state.vy, cfg.NU, dt)

    state.vx = advection.advect(state.vx, state.vx, state.vy, dt)
    state.vy = advection.advect(state.vy, state.vx, state.vy, dt)

    state.vx, state.vy = boundary.apply_velocity_boundary(state.vx, state.vy)

    state.p = pressure.pressure_solve(state.vx, state.vy)
    state.vx, state.vy = pressure.subtract_pressure_gradient(
        state.vx, state.vy, state.p
    )

    # --- Skalarupdates ---
    state.Tp = advection.advect(state.Tp, state.vx, state.vy, dt)
    state.q  = advection.advect(state.q,  state.vx, state.vy, dt)

    state.Tp = adiabatic.apply_adiabatic_cooling(state.Tp, state.vy, dt)
    state.Tp = diffusion.diffuse(state.Tp, cfg.ALPHA, dt)
    state.Tp = radiation.apply_radiation_cooling(state.Tp, dt)

    state.Tp = boundary.apply_periodic_x(state.Tp)
    state.q  = boundary.apply_periodic_x(state.q)
    state.c  = boundary.apply_periodic_x(state.c)

    state.Tp, state.q, state.c = condensation.apply_condensation(
        state.Tp, state.q, state.c, T_BG
    )
    state.c = condensation.apply_precipitation(state.c)

    state.Tp, state.q, state.c = boundary.apply_ground_boundary(
        state.Tp, state.q, state.c, T_BG, boden
    )

    state.q = np.clip(state.q, 0, 1)
    state.c = np.clip(state.c, 0, 1)

    return dt
