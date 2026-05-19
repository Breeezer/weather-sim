"""
Diffusion - Wärme- und Impulsverteilung durch lokalen Austausch.

Diskretisierung der Diffusionsgleichung ∂F/∂t = D · ∇²F mit zentralen
finiten Differenzen für den Laplace-Operator (Fünf-Punkt-Stern).

Die zweite Ableitung misst die Krümmung: Werte unter dem Nachbar-
mittelwert wachsen, Werte darüber sinken. Das System tendiert zum
lokalen Gleichgewicht.

Stabilitätsbedingung (explizites Euler): dt < dx² / (4·D) in 2D.

Der Kern ist in Numba parallelisiert.
"""

import numba
import numpy as np

from . import config as cfg


def diffuse(F, D, dt):
    """
    Wendet einen Diffusionsschritt auf F an.

    F_neu = F + D · dt / dx² · (Σ Nachbarn - 4 · F)

    Randbedingungen:
        oben/unten:    Neumann (Kopie vom Innennachbarn → kein Fluss)
        links/rechts:  periodisch

    Args:
        F:  Eingabefeld (NY, NX)
        D:  Diffusionskoeffizient
        dt: Zeitschritt

    Returns:
        Neues Feld nach einem Diffusionsschritt
    """
    return _diffuse_kernel(F, D, dt, cfg.DX, cfg.NY, cfg.NX)


@numba.njit(cache=True, parallel=True)
def _diffuse_kernel(F, D, dt, DX, NY, NX):
    """
    Numba-Kernel: 2D-Laplace-Operator als Fünf-Punkt-Stern,
    parallelisiert über die äußere Schleife.
    """
    out   = F.copy()
    coeff = D * dt / (DX * DX)

    # Innenpunkte
    for i in numba.prange(1, NY - 1):
        for j in range(1, NX - 1):
            out[i, j] = F[i, j] + coeff * (
                F[i-1, j] + F[i+1, j]
                + F[i, j-1] + F[i, j+1]
                - 4.0 * F[i, j]
            )

    # Neumann oben/unten
    for j in range(NX):
        out[0, j]    = out[1, j]
        out[NY-1, j] = out[NY-2, j]
    # Periodisch links/rechts
    for i in range(NY):
        out[i, 0]    = out[i, NX-2]
        out[i, NX-1] = out[i, 1]

    return out