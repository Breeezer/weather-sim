"""
Auftrieb - die treibende Kraft der Konvektion.

Boussinesq-Näherung: Dichteunterschiede wirken nur über den Auftriebs-
term, sonst gilt Inkompressibilität. Die Auftriebskraft ist linear in
der Temperaturanomalie T' (Abweichung von T_BG).

Vorzeichen: vy positiv = nach unten, also vy nimmt ab bei Aufstieg.

Feuchtebeitrag: feuchte Luft ist leichter als trockene (Wasserdampf
hat geringere Molmasse als N2/O2). Der Effekt ist klein, aber relevant
für die Wolkenbildung.
"""

from . import config as cfg


def apply_buoyancy(vy, Tp, q, dt):
    """
    Wendet den Boussinesq-Auftrieb auf die vertikale Geschwindigkeit an.

    F_y = β · (T' + 0.1 · (q - q̄))     [aufwärts gerichtet wenn positiv]
    vy_neu = vy - F_y · dt              [Minus weil vy nach unten zeigt]

    Args:
        vy: Vertikale Geschwindigkeit
        Tp: Temperaturanomalie
        q:  Wasserdampf
        dt: Zeitschritt

    Returns:
        Aktualisiertes vy
    """
    buoyancy = cfg.BETA * Tp + 0.1 * cfg.BETA * (q - q.mean())
    return vy - buoyancy * dt
