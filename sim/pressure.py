"""
Druckprojektion - Erzwingung der Inkompressibilität ∇·v = 0.

Nach allen Kraftaktualisierungen ist v* typischerweise nicht mehr
divergenzfrei. Die Helmholtz-Zerlegung sagt: jedes glatte Vektorfeld
lässt sich eindeutig zerlegen in

    v* = v + ∇p

wobei ∇·v = 0. Wir suchen v, indem wir den Gradiententeil abziehen.
Divergenz auf beiden Seiten ergibt die Poisson-Gleichung

    ∇²p = ∇·v*

Wir lösen sie iterativ (Gauss-Seidel), berechnen ∇p, ziehen es ab.
"""

import numpy as np

from . import config as cfg


def pressure_solve(vx, vy):
    """
    Löst die Poisson-Gleichung ∇²p = ∇·v iterativ.

    Diskretisierung der Poisson-Gleichung mit zentralen Differenzen:
        (p_l + p_r + p_o + p_u - 4·p) / dx² = div
    Auflösen nach p:
        p = (p_l + p_r + p_o + p_u - dx²·div) / 4

    Jeder Punkt wird zum Mittelwert seiner Nachbarn minus die lokale
    Divergenz. Nach vielen Iterationen konvergiert das Feld zur Lösung.

    Args:
        vx, vy: Möglicherweise nicht divergenzfreies Geschwindigkeitsfeld

    Returns:
        Druckfeld p (NY, NX)
    """
    p = np.zeros((cfg.NY, cfg.NX))
    div = _divergence(vx, vy)

    for _ in range(cfg.PRESSURE_ITERATIONS):
        p_new = p.copy()
        p_new[1:-1, 1:-1] = (
            p[0:-2, 1:-1] + p[2:, 1:-1]
            + p[1:-1, 0:-2] + p[1:-1, 2:]
            - cfg.DX**2 * div[1:-1, 1:-1]
        ) / 4.0
        # Randbedingungen: Neumann oben/unten, periodisch links/rechts
        p_new[0, :]  = p_new[1, :]
        p_new[-1, :] = p_new[-2, :]
        p_new[:, 0]  = p_new[:, -2]
        p_new[:, -1] = p_new[:, 1]
        p = p_new

    return p


def subtract_pressure_gradient(vx, vy, p):
    """
    Zieht den Druckgradienten vom Geschwindigkeitsfeld ab.

    v_neu = v* - ∇p   →   ∇·v_neu = 0  (bis auf numerische Genauigkeit)

    Args:
        vx, vy: Aktuelles Feld
        p:      Druckfeld aus pressure_solve()

    Returns:
        (vx_neu, vy_neu) - divergenzfrei
    """
    vx_new = vx.copy()
    vy_new = vy.copy()
    vx_new[1:-1, 1:-1] -= (p[1:-1, 2:] - p[1:-1, 0:-2]) / (2 * cfg.DX)
    vy_new[1:-1, 1:-1] -= (p[2:, 1:-1] - p[0:-2, 1:-1]) / (2 * cfg.DX)
    return vx_new, vy_new


def _divergence(vx, vy):
    """Berechnet ∇·v mit zentralen Differenzen. Interner Helper."""
    div = np.zeros_like(vx)
    div[1:-1, 1:-1] = (
        (vx[1:-1, 2:] - vx[1:-1, 0:-2]) / (2 * cfg.DX)
        + (vy[2:, 1:-1] - vy[0:-2, 1:-1]) / (2 * cfg.DX)
    )
    return div
