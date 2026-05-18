"""
Randbedingungen für alle Felder.

Übersicht:

    Rand          | Geschwindigkeit       | Skalare (Tp, q, c)
    --------------+-----------------------+-------------------
    oben/unten    | vy = 0, vx free-slip  | Neumann (∂F/∂n = 0)
    links/rechts  | periodisch            | periodisch

Am Boden zusätzlich Dirichlet-Bedingungen für Tp, q und c (feste Werte).

Free-slip bedeutet: keine Reibung an Ober-/Unterkante (vx unverändert),
aber kein Fluss durch sie hindurch (vy = 0). Periodische Seitenränder
erlauben Wirbeln, durch den Rand zu wandern - vermeidet artifizielle
stehende Konvektionszellen.
"""

import numpy as np

from . import config as cfg


def apply_velocity_boundary(vx, vy):
    """
    Randbedingungen für das Geschwindigkeitsfeld.

    Args:
        vx, vy: Geschwindigkeitskomponenten

    Returns:
        (vx, vy) mit angepassten Rändern
    """
    # vy = 0 oben und unten (geschlossen)
    vy[0, :]  = 0
    vy[-1, :] = 0

    # vx free-slip oben/unten (kopiert von Innennachbar)
    vx[0, :]  = vx[1, :]
    vx[-1, :] = vx[-2, :]

    # Periodisch links/rechts
    vx[:, 0]  = vx[:, -2]
    vx[:, -1] = vx[:, 1]
    vy[:, 0]  = vy[:, -2]
    vy[:, -1] = vy[:, 1]

    return vx, vy


def apply_periodic_x(F):
    """
    Periodische Randbedingung in x-Richtung für ein Skalarfeld.

    Args:
        F: Feld (NY, NX)

    Returns:
        F mit angepassten linken/rechten Spalten
    """
    F[:, 0]  = F[:, -2]
    F[:, -1] = F[:, 1]
    return F


def apply_ground_boundary(Tp, q, c, T_BG, boden):
    """
    Dirichlet-Bedingungen am Boden für Tp, q, c.

    - Tp[unten] = boden - T_BG[unten]    (Bodenanomalie)
    - q[unten]  = 60% der Bodensättigung (feuchte aber untersättigte Luft)
    - c[unten]  = 0                       (Wolken nie am Boden)

    Args:
        Tp, q, c: Felder
        T_BG:     Hintergrundprofil
        boden:    Bodentemperaturprofil (NX,)

    Returns:
        (Tp, q, c) modifiziert
    """
    Tp[-1, :] = boden - T_BG[-1]

    q_sat_boden = cfg.Q_SAT_BASE * boden / cfg.T_BODEN_MEAN
    q[-1, :] = np.clip(q_sat_boden * cfg.Q_GROUND_FRACTION, 0, 1)

    c[-1, :] = 0.0

    return Tp, q, c
