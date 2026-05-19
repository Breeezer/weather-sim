"""
Semi-Lagrange-Advektion.

Skalarfelder werden mit der Strömung transportiert. Idee: statt
vorwärts ("wohin geht der Wert dieser Zelle") zu integrieren, schaut
man rückwärts ("woher kam der Wert, der jetzt hier ist"). Die
Quellposition wird mit der lokalen Geschwindigkeit zurückverfolgt
und der Wert dort durch bilineare Interpolation bestimmt.

Vorteile:
    - Bedingungslos stabil (keine CFL-Beschränkung)
    - Einfach zu vektorisieren / kompilieren

Nachteile:
    - Künstliche numerische Diffusion durch wiederholte Interpolation
    - Nicht streng massenerhaltend (für unsere Zwecke ok)

Die heiße Schleife ist in einem Numba-Kernel kompiliert - typisch
10x schneller als die NumPy-Variante mit meshgrid und fancy indexing.
"""

import numba
import numpy as np

from . import config as cfg


def advect(F, vx, vy, dt):
    """
    Advektiert F entlang des Geschwindigkeitsfeldes (vx, vy).

    Schritte:
        1. Quellposition rückwärts: src = pos - v·dt
        2. Vier umliegende Gitterpunkte identifizieren
        3. Bilinear interpolieren

    Randbedingungen:
        Vertikal:    clip auf [0, NY-1]
        Horizontal:  periodisch (modulo NX)

    Args:
        F:      Zu transportierendes Feld (NY, NX)
        vx, vy: Geschwindigkeitsfelder (NY, NX)
        dt:     Zeitschritt

    Returns:
        Advektiertes Feld
    """
    return _advect_kernel(F, vx, vy, dt, cfg.DX, cfg.NY, cfg.NX)


@numba.njit(cache=True, parallel=True)
def _advect_kernel(F, vx, vy, dt, DX, NY, NX):
    """
    Numba-Kernel: pro Gitterpunkt rückwärts verfolgen und bilinear
    interpolieren. Parallelisiert über i - jede Zelle ist unabhängig.
    """
    out = np.empty_like(F)
    NY_max = NY - 1.001
    NX_max = NX - 1.001

    for i in numba.prange(NY):
        for j in range(NX):
            # Quellposition (kontinuierliche Gitterkoordinaten)
            sr = i - dt * vy[i, j] / DX
            sc = j - dt * vx[i, j] / DX

            # Vertikal: auf gültigen Bereich klemmen (kein Wrap)
            if sr < 0.0:
                sr = 0.0
            elif sr > NY_max:
                sr = NY_max

            # Horizontal: periodisch (modulo NX, Resultat immer >= 0)
            sc = sc - NX * np.floor(sc / NX)
            if sc > NX_max:
                sc = NX_max

            # Vier umliegende Gitterindizes
            r0 = int(sr)
            r1 = r0 + 1
            if r1 > NY - 1:
                r1 = NY - 1
            c0 = int(sc)
            c1 = (c0 + 1) % NX

            # Bruchteilskoordinaten innerhalb der Zelle (0..1)
            dr = sr - r0
            dc = sc - c0

            # Bilineare Interpolation
            out[i, j] = (
                (1.0 - dr) * (1.0 - dc) * F[r0, c0]
              + (1.0 - dr) *        dc  * F[r0, c1]
              +        dr  * (1.0 - dc) * F[r1, c0]
              +        dr  *        dc  * F[r1, c1]
            )
    return out