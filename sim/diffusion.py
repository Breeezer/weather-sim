"""
Diffusion - Wärme- und Impulsverteilung durch lokalen Austausch.

Diskretisierung der Diffusionsgleichung ∂F/∂t = D · ∇²F mit zentralen
finiten Differenzen für den Laplace-Operator (Fünf-Punkt-Stern).

Die zweite Ableitung misst die Krümmung: Werte unter dem Nachbar-
mittelwert wachsen, Werte darüber sinken. Das System tendiert zum
lokalen Gleichgewicht.

Stabilitätsbedingung (explizites Euler): dt < dx² / (4·D) in 2D.
"""

import numpy as np

from . import config as cfg


def diffuse(F, D, dt):
    """
    Wendet einen Diffusionsschritt auf F an.

    F_neu = F + D · dt / dx² · (Σ Nachbarn - 4 · F)

    Randbedingungen:
        oben/unten:    Neumann (Kopie vom Innennachbarn → kein Fluss)
        links/rechts:  periodisch (Kopie der gegenüberliegenden Seite)

    Args:
        F: Eingabefeld (NY, NX)
        D: Diffusionskoeffizient
        dt: Zeitschritt

    Returns:
        Neues Feld nach einem Diffusionsschritt
    """
    F_new = F.copy()

    # Innenpunkte: diskreter Laplace-Operator
    F_new[1:-1, 1:-1] = F[1:-1, 1:-1] + D * dt / cfg.DX**2 * (
        F[0:-2, 1:-1] + F[2:, 1:-1]      # oberer und unterer Nachbar
        + F[1:-1, 0:-2] + F[1:-1, 2:]    # linker und rechter Nachbar
        - 4 * F[1:-1, 1:-1]
    )

    # Randbedingungen
    F_new[0, :]  = F_new[1, :]
    F_new[-1, :] = F_new[-2, :]
    F_new[:, 0]  = F_new[:, -2]
    F_new[:, -1] = F_new[:, 1]

    return F_new
