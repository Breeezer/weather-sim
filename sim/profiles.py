"""
Statische Hintergrundprofile.

T_BG ist das vertikale Referenztemperaturprofil der Atmosphäre. Es
wird NIE verändert - die Simulation transportiert nur die Anomalie
T' = T - T_BG. Dadurch kann das Hintergrundprofil nicht von der
Strömung verwirbelt werden.

boden ist die horizontale Bodentemperaturverteilung - mehrere
überlagerte Sinuswellen erzeugen ein "natürliches" Profil mit
warmen und kühleren Bereichen.
"""

import numpy as np

from . import config as cfg


def make_T_BG():
    """
    Erstellt das vertikale Hintergrundprofil mit Tropopause.

    Aufbau:
        Troposphäre  (0 ... H_TROPO):       linear, T fällt mit Höhe
        Stratosphäre (H_TROPO ... H_TOTAL): kubisch geglättet, T steigt

    Die kubische Glättung (3t² - 2t³, "smoothstep") sorgt für einen
    knickfreien Übergang an der Tropopause. Diese Funktion ist das
    eindeutige Polynom dritten Grades mit f(0)=0, f(1)=1 und Ableitung
    null an beiden Enden - damit gibt es keine sichtbare horizontale
    Linie in der Farbkodierung.

    Returns:
        T_BG: 1D-Array (NY,), Index 0 = Stratosphäre oben, NY-1 = Boden
    """
    T_BG = np.zeros(cfg.NY)

    for i in range(cfg.NY):
        # Höhe dieser Zeile in Metern (Boden = 0, oberster Index = H_TOTAL)
        h = cfg.H_TOTAL * (cfg.NY - 1 - i) / (cfg.NY - 1)

        if h <= cfg.H_TROPO:
            # Troposphäre: linear von Boden (0.85*T_BODEN_MEAN) bis T_TOP
            t = h / cfg.H_TROPO
            T_BG[i] = cfg.T_BODEN_MEAN * 0.85 * (1 - t) + cfg.T_TOP * t
        else:
            # Stratosphäre: smoothstep-Übergang nach T_TOP + offset
            t = (h - cfg.H_TROPO) / (cfg.H_TOTAL - cfg.H_TROPO)
            t_smooth = t * t * (3 - 2 * t)
            T_BG[i] = cfg.T_TOP + t_smooth * cfg.T_STRAT_OFFSET

    return T_BG


def make_boden(seed=42):
    """
    Erstellt das horizontale Bodentemperaturprofil.

    Mehrere überlagerte Sinuswellen mit zufälligen Wellenzahlen, Phasen
    und Amplituden ergeben ein natürlich wirkendes Profil mit lokalen
    Hot Spots und kühleren Zonen. Diese treiben die Konvektion an.

    Args:
        seed: Zufallsseed - verschiedene Seeds = verschiedene Landschaften

    Returns:
        boden: 1D-Array der Länge NX
    """
    rng = np.random.default_rng(seed)
    j = np.arange(cfg.NX)
    boden = np.full(cfg.NX, cfg.T_BODEN_MEAN, dtype=float)

    n_waves = 9
    for _ in range(n_waves):
        k   = rng.uniform(1.5, 6.0) * 2 * np.pi / cfg.NX
        phi = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.3, 1.0) * cfg.T_BODEN_AMP / n_waves
        boden += amp * np.sin(k * j + phi)

    return boden
