"""
Semi-Lagrange-Advektion.

Skalarfelder werden mit der Strömung transportiert. Idee: statt
vorwärts ("wohin geht der Wert dieser Zelle") zu integrieren, schaut
man rückwärts ("woher kam der Wert, der jetzt hier ist"). Die
Quellposition wird mit der lokalen Geschwindigkeit zurückverfolgt
und der Wert dort durch bilineare Interpolation bestimmt.

Vorteile:
    - Bedingungslos stabil (keine CFL-Beschränkung)
    - Einfach zu vektorisieren

Nachteile:
    - Künstliche numerische Diffusion durch wiederholte Interpolation
    - Nicht streng massenerhaltend (für unsere Zwecke ok)
"""

import numpy as np

from . import config as cfg


def advect(F, vx, vy, dt):
    """
    Advektiert F entlang des Geschwindigkeitsfeldes (vx, vy).

    Schritte:
        1. Quellposition rückwärts berechnen: src = pos - v·dt
        2. Vier umliegende Gitterpunkte identifizieren
        3. Bilinear interpolieren

    Randbedingungen:
        Vertikal:    clip auf [0, NY-1] (kein Wrap)
        Horizontal:  modulo NX (periodisch)

    Args:
        F:      Zu transportierendes Feld (NY, NX)
        vx, vy: Geschwindigkeitsfelder (NY, NX)
        dt:     Zeitschritt

    Returns:
        Advektiertes Feld
    """
    # Gitterpositionen als Koordinatenmatrizen
    rows, cols = np.meshgrid(
        np.arange(cfg.NY), np.arange(cfg.NX), indexing='ij'
    )

    # Quellposition (kontinuierlich, in Gitterindizes)
    src_row = np.clip(rows - dt * vy / cfg.DX, 0, cfg.NY - 1.001)
    src_col = (cols - dt * vx / cfg.DX) % cfg.NX
    src_col = np.clip(src_col, 0, cfg.NX - 1.001)

    # Vier umliegende ganzzahlige Gitterindizes
    r0 = src_row.astype(int)
    r1 = np.clip(r0 + 1, 0, cfg.NY - 1)
    c0 = src_col.astype(int)
    c1 = (c0 + 1) % cfg.NX

    # Bruchteilskoordinaten innerhalb der Zelle (0..1)
    dr = src_row - r0
    dc = src_col - c0

    # Bilineare Interpolation der vier Eckwerte
    return (
        (1 - dr) * (1 - dc) * F[r0, c0]
      + (1 - dr) *      dc  * F[r0, c1]
      +      dr  * (1 - dc) * F[r1, c0]
      +      dr  *      dc  * F[r1, c1]
    )
