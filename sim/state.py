"""
Zustandscontainer und Anfangszustand.

State kapselt alle zeitabhängigen Felder der Simulation. Statische
Profile (T_BG, boden) gehören NICHT hierher - sie sind externe
Konstanten.

Vorzeichenkonvention:
    Index [0, j]    = oberste Zeile (Stratosphäre)
    Index [NY-1, j] = unterste Zeile (Boden)
    vy > 0          = Strömung nach unten
    vy < 0          = Aufstieg
"""

from dataclasses import dataclass

import numpy as np

from . import config as cfg


@dataclass
class State:
    """
    Alle dynamischen Felder der Simulation. Alle Form (NY, NX).

    Attribute:
        Tp: Temperaturanomalie T' = T_absolut - T_BG
        vx: Horizontale Geschwindigkeit
        vy: Vertikale Geschwindigkeit (positiv = nach unten)
        q:  Wasserdampf (Mischungsverhältnis)
        c:  Wolkenwasser (kondensierte Tröpfchen)
        p:  Druck (nur Hilfsfeld für Inkompressibilität)
    """
    Tp: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    q:  np.ndarray
    c:  np.ndarray
    p:  np.ndarray


def initial_state(T_BG, boden):
    """
    Erstellt den Anfangszustand.

    - Strömung und Druck: null überall (ruhende Atmosphäre)
    - Temperaturanomalie: null überall, am Boden = boden - T_BG[-1]
    - Feuchte: 30% der lokalen Sättigung (untersättigt)
    - Wolkenwasser: null

    Args:
        T_BG: Hintergrundprofil (NY,)
        boden: Bodenprofil (NX,)

    Returns:
        Initialisierter State
    """
    shape = (cfg.NY, cfg.NX)
    Tp = np.zeros(shape)
    vx = np.zeros(shape)
    vy = np.zeros(shape)
    q  = np.zeros(shape)
    c  = np.zeros(shape)
    p  = np.zeros(shape)

    # Feuchteprofil: pro Höhenschicht 30% der dortigen Sättigung
    for i in range(cfg.NY):
        q_sat = cfg.Q_SAT_BASE * np.exp(
            -cfg.Q_SAT_FALLOFF * (1 - T_BG[i] / cfg.T_BODEN_MEAN)
        )
        q[i, :] = q_sat * 0.3

    # Bodentemperatur als Anomalie einprägen
    Tp[-1, :] = boden - T_BG[-1]

    return State(Tp=Tp, vx=vx, vy=vy, q=q, c=c, p=p)
