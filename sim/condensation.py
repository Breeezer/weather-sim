"""
Kondensation - Phasenübergang Wasserdampf → Wolkenwasser.

Wenn die Feuchte q die Sättigungsgrenze q_sat(T) übersteigt, kondensiert
der Überschuss zu Wolkentröpfchen c. Drei gekoppelte Effekte:

    1. Massenerhaltung: q verliert genau das, was c gewinnt
    2. Latente Wärme: Kondensation setzt Energie frei → T' steigt
    3. Verstärkung: Erwärmung → mehr Auftrieb → mehr Aufstieg → mehr
       Kondensation. Dieser Rückkopplungsmechanismus treibt Cumulus
       und Cumulonimbus-Entwicklung an.

Sättigungsfeuchte: vereinfachte Clausius-Clapeyron-Form
    q_sat(T) = Q_SAT_BASE · exp(-k · (1 - T/T_BODEN_MEAN))

Wichtig: q_sat verwendet die LOKALE absolute Temperatur (Tp + T_BG),
nicht nur das Hintergrundprofil. Sonst würden Wolken am heißen Boden
entstehen, statt erst nach Aufstieg und adiabatischer Abkühlung.

Niederschlag wird stark vereinfacht: c nimmt pro Schritt um einen
festen Faktor ab - keine Tropfenphysik, keine Fallgeschwindigkeit.
"""

import numpy as np

from . import config as cfg


def apply_condensation(Tp, q, c, T_BG):
    """
    Wendet Kondensation an: Dampfüberschuss wird zu Wolkenwasser,
    latente Wärme wird freigesetzt.

    Schritte:
        1. Lokale absolute Temperatur: T = Tp + T_BG
        2. Sättigungsfeuchte: q_sat = Q_SAT_BASE · exp(-k(1 - T/T_mean))
        3. Überschuss: excess = max(q - q_sat, 0)
        4. Phasenübergang: q -= excess, c += excess
        5. Latente Wärme: Tp += L · excess

    Args:
        Tp: Temperaturanomalie
        q:  Wasserdampf
        c:  Wolkenwasser
        T_BG: Hintergrundprofil (NY,) - für Berechnung der absoluten T

    Returns:
        (Tp_neu, q_neu, c_neu)
    """
    # Absolute Temperatur (Broadcasting: NY,1 + NY,NX = NY,NX)
    T_abs = Tp + T_BG[:, np.newaxis]

    # Sättigungsfeuchte - exponentiell fallend bei sinkender T
    q_sat = cfg.Q_SAT_BASE * np.exp(
        -cfg.Q_SAT_FALLOFF * (1 - T_abs / cfg.T_BODEN_MEAN)
    )
    q_sat = np.clip(q_sat, 0, 1)

    # Überschuss = wieviel Dampf über der Sättigung liegt
    excess = np.maximum(q - q_sat, 0)

    # Phasenübergang mit latenter Wärmefreisetzung
    Tp_new = Tp + cfg.LATENT_HEAT * excess
    q_new  = q - excess
    c_new  = c + excess

    return Tp_new, q_new, c_new


def apply_precipitation(c):
    """
    Reduziert Wolkenwasser durch Niederschlag.

    Stark vereinfacht: c *= RAIN_FACTOR pro Schritt. Verhindert dass
    Wolken sich unbegrenzt akkumulieren.

    Args:
        c: Wolkenwasser

    Returns:
        Reduziertes c
    """
    return c * cfg.RAIN_FACTOR
