"""
CFL-Bedingung - adaptive Zeitschrittweite.

Courant-Friedrichs-Lewy: Information darf pro Zeitschritt höchstens
eine Gitterzelle zurücklegen. Bei schneller Strömung muss dt kleiner
werden, sonst wird die Simulation ungenau oder instabil.

Semi-Lagrange ist zwar bedingungslos stabil, aber die Druckprojektion
und die Trajektoriengenauigkeit profitieren trotzdem von einer
moderaten CFL-Zahl.
"""

import numpy as np

from . import config as cfg


def compute_dt(vx, vy):
    """
    Adaptive Zeitschrittweite aus der aktuellen Maximalgeschwindigkeit.

    dt = clamp(0.5 · dx / v_max, DT_MIN, DT_MAX)

    Bei sehr kleinen Geschwindigkeiten (Simulationsstart) wird DT_MAX
    verwendet, ohne Division durch null.

    Args:
        vx, vy: Geschwindigkeitsfelder

    Returns:
        Zeitschritt dt
    """
    v_max = np.sqrt(vx**2 + vy**2).max()
    if v_max < 1e-6:
        return cfg.DT_MAX

    dt = 0.5 * cfg.DX / v_max
    return float(np.clip(dt, cfg.DT_MIN, cfg.DT_MAX))
