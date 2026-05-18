"""
Adiabatische Abkühlung - aufsteigende Luft kühlt durch Expansion.

In der Realität: aufsteigende Luft expandiert weil der Umgebungsdruck
mit der Höhe abnimmt. Diese Expansion erfolgt ohne Wärmeaustausch mit
der Umgebung (adiabatisch) und kühlt die Luft ab.

Im Boussinesq-Modell existiert kein thermodynamischer Druck. Der Effekt
wird daher als expliziter Quellterm modelliert:

    dT'/dt = Γ · vy        (vy negativ = aufsteigend → T' nimmt ab)

Dieser Term ist essenziell: ohne ihn würde aufsteigende Luft ihre
Temperaturanomalie behalten und nirgendwo den Taupunkt erreichen.
Wolken entstünden direkt am Boden statt in mittlerer Höhe.
"""

from . import config as cfg


def apply_adiabatic_cooling(Tp, vy, dt):
    """
    Wendet adiabatische Abkühlung auf die Temperaturanomalie an.

    Tp_neu = Tp + Γ · vy · dt

    Args:
        Tp: Temperaturanomalie
        vy: Vertikale Geschwindigkeit (positiv = nach unten)
        dt: Zeitschritt

    Returns:
        Aktualisierte Anomalie
    """
    return Tp + cfg.GAMMA_ADIAB * vy * dt
