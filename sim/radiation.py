"""
Strahlungsabkühlung - Relaxation der Anomalie gegen das Hintergrundprofil.

Stark vereinfachtes Strahlungsmodell: T' relaxiert mit Rate λ gegen null
(d.h. T → T_BG). Höhenabhängig: oben stärker (mehr direkte Abstrahlung
in den Weltraum), unten schwächer (Treibhauseffekt, Bodenkontakt).

Realistischere Modelle würden Wolken (kurzwelliger Albedo-Effekt,
langwellige Abstrahlung) berücksichtigen - hier weggelassen.
"""

import numpy as np

from . import config as cfg


def apply_radiation_cooling(Tp, dt):
    """
    Relaxiert Tp gegen null mit höhenabhängiger Rate.

    Tp_neu = Tp - λ · Tp · f(z) · dt

    f(z) linear von 1.5 (oben) bis 0.5 (unten).

    Args:
        Tp: Temperaturanomalie
        dt: Zeitschritt

    Returns:
        Aktualisierte Anomalie
    """
    height_factor = np.linspace(1.5, 0.5, cfg.NY)[:, np.newaxis]
    return Tp - cfg.LAMBDA_RAD * Tp * dt * height_factor
