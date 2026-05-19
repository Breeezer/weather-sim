"""
Druckprojektion - Erzwingung der Inkompressibilität ∇·v = 0.

Nach allen Kraftaktualisierungen ist v* typischerweise nicht mehr
divergenzfrei. Die Helmholtz-Zerlegung sagt: jedes glatte Vektorfeld
lässt sich eindeutig zerlegen in

    v* = v + ∇p

wobei ∇·v = 0. Wir suchen v, indem wir den Gradiententeil abziehen.
Divergenz auf beiden Seiten ergibt die Poisson-Gleichung

    ∇²p = ∇·v*

Wir lösen sie iterativ. Die heiße Schleife (PRESSURE_ITERATIONS ×
NY × NX Operationen) ist in einem Numba-Kernel kompiliert.
"""

import numba
import numpy as np

from . import config as cfg


def pressure_solve(vx, vy):
    """
    Löst ∇²p = ∇·v iterativ via Jacobi-Verfahren.

    Diskretisierung mit zentralen Differenzen:
        (p_l + p_r + p_o + p_u - 4·p) / dx² = div
    Auflösen nach p:
        p_neu = (p_l + p_r + p_o + p_u - dx²·div) / 4

    Args:
        vx, vy: Möglicherweise nicht divergenzfreies Geschwindigkeitsfeld

    Returns:
        Druckfeld p (NY, NX)
    """
    div = _divergence(vx, vy)
    return _poisson_kernel(div, cfg.PRESSURE_ITERATIONS, cfg.DX,
                           cfg.NY, cfg.NX)


def subtract_pressure_gradient(vx, vy, p):
    """
    Zieht ∇p von v* ab, damit das Resultat divergenzfrei ist.

    v_neu = v* - ∇p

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
    """Berechnet ∇·v mit zentralen Differenzen."""
    div = np.zeros_like(vx)
    div[1:-1, 1:-1] = (
        (vx[1:-1, 2:] - vx[1:-1, 0:-2]) / (2 * cfg.DX)
        + (vy[2:, 1:-1] - vy[0:-2, 1:-1]) / (2 * cfg.DX)
    )
    return div


@numba.njit(cache=True, parallel=True)
def _poisson_kernel(div, iterations, DX, NY, NX):
    """
    Numba-Kernel: Jacobi-Iteration für die Poisson-Gleichung,
    parallelisiert über die äußere Schleife.

    Zwei Buffer (p, p_new) garantieren Jacobi-Semantik: alle Updates
    einer Iteration sehen nur den Stand der vorherigen Iteration.
    Damit kann die i-Schleife problemlos parallelisiert werden.
    """
    p     = np.zeros((NY, NX))
    p_new = np.zeros((NY, NX))
    dx2   = DX * DX

    for _ in range(iterations):
        # Innenpunkte - parallelisiert über i
        for i in numba.prange(1, NY - 1):
            for j in range(1, NX - 1):
                p_new[i, j] = (
                    p[i-1, j] + p[i+1, j]
                    + p[i, j-1] + p[i, j+1]
                    - dx2 * div[i, j]
                ) / 4.0

        # Randbedingungen (klein, sequentiell)
        for j in range(NX):
            p_new[0, j]    = p_new[1, j]
            p_new[NY-1, j] = p_new[NY-2, j]
        for i in range(NY):
            p_new[i, 0]    = p_new[i, NX-2]
            p_new[i, NX-1] = p_new[i, 1]

        # Buffer-Tausch via parallele Kopie
        for i in numba.prange(NY):
            for j in range(NX):
                p[i, j] = p_new[i, j]

    return p