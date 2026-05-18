"""
WebSocket-Server.

Hält den Simulationszustand, führt pro Frame einen Schritt aus und
sendet die Felder an den Browser. Browser verbindet sich auf
ws://localhost:8765 und rendert die Daten.

Pro Frame werden gesendet:
    - Temperaturfeld (absolute T = Tp + T_BG, normiert auf 0..1)
    - Wolkenwasser c
    - Ausgedünntes Geschwindigkeitsfeld für Pfeile
"""

import asyncio
import json

import websockets

from . import config as cfg
from . import profiles, step
from .state import initial_state


def sample_vectors(vx, vy, stride=8):
    """
    Reduziert das Vektorfeld auf ein gröberes Gitter für die Darstellung.

    Args:
        vx, vy: Geschwindigkeitsfelder
        stride: Schrittweite zwischen Pfeilen

    Returns:
        Liste von [i, j, vx, vy] für jeden zweiten Gitterpunkt
    """
    arrows = []
    for i in range(0, cfg.NY, stride):
        for j in range(0, cfg.NX, stride):
            arrows.append([i, j, float(vx[i, j]), float(vy[i, j])])
    return arrows


def serialize_state(state, T_BG, t_sim, dt):
    """
    Wandelt den State in ein JSON-serialisierbares Dict.

    Tp (Anomalie) und T_BG (Hintergrundprofil) werden getrennt
    geliefert. Der Client setzt sie zusammen und kann das
    Hintergrundprofil optional weglassen.
    """
    return {
        "t":      round(t_sim, 2),
        "dt":     round(dt, 4),
        "ny":     cfg.NY,
        "nx":     cfg.NX,
        "Tp":     state.Tp.tolist(),
        "T_BG":   T_BG.tolist(),
        "T_norm": cfg.T_BODEN_MEAN,
        "clouds": state.c.tolist(),
        "arrows": sample_vectors(state.vx, state.vy),
    }


async def handler(websocket):
    """
    Verarbeitet eine Browser-Verbindung. Jede Verbindung bekommt einen
    eigenen Simulationszustand.
    """
    print("Client verbunden")
    T_BG  = profiles.make_T_BG()
    boden = profiles.make_boden()
    state = initial_state(T_BG, boden)
    t_sim = 0.0

    try:
        while True:
            dt = step.perform_step(state, T_BG, boden)
            t_sim += dt

            payload = serialize_state(state, T_BG, t_sim, dt)
            await websocket.send(json.dumps(payload))

            await asyncio.sleep(cfg.STEP_INTERVAL)

    except websockets.exceptions.ConnectionClosed:
        print("Client getrennt")


async def main():
    """Startet den WebSocket-Server."""
    print(f"Server läuft auf ws://{cfg.WS_HOST}:{cfg.WS_PORT}")
    print(f"Gitter: {cfg.NX}x{cfg.NY}, "
          f"Höhe {cfg.H_TOTAL}m, Tropopause {cfg.H_TROPO}m")

    async with websockets.serve(handler, cfg.WS_HOST, cfg.WS_PORT):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())