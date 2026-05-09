import asyncio
import json
import numpy as np
import websockets

# --- Gitter-Parameter ---
GRID_N = 40          # NxN Zellen
ALPHA  = 1.0         # thermische Diffusivität (dimensionslos)
DX     = 1.0         # Zellgröße (dimensionslos)
DT     = 0.2         # Zeitschritt (stabil für 2D: dt < dx²/(4*alpha) = 0.25)
STEP_INTERVAL = 0.05 # Sekunden Realzeit pro Simulationsschritt

# --- Startzustand ---
def init_grid():
    T = np.zeros((GRID_N, GRID_N), dtype=float)
    # Hotspot in der Mitte
    cx, cy = GRID_N // 2, GRID_N // 2
    T[cx][cy] = 100.0
    return T

# --- Ein Simulationsschritt ---
def step(T):
    T_new = T.copy()
    # Innere Zellen
    T_new[1:-1, 1:-1] = (
        T[1:-1, 1:-1]
        + ALPHA * DT / DX**2 * (
            T[0:-2, 1:-1]   # oben
          + T[2:,   1:-1]   # unten
          + T[1:-1, 0:-2]   # links
          + T[1:-1, 2:  ]   # rechts
          - 4 * T[1:-1, 1:-1]
        )
    )
    # Rand: Wärmefluss = 0 (Neumann-Bedingung)
    # Randزellen kopieren ihren inneren Nachbarn
    T_new[0, :]  = T_new[1, :]
    T_new[-1, :] = T_new[-2, :]
    T_new[:, 0]  = T_new[:, 1]
    T_new[:, -1] = T_new[:, -2]
    return T_new

# --- WebSocket Handler ---
async def handler(websocket):
    print("Client verbunden")
    T = init_grid()
    t_sim = 0.0

    # Startzustand senden
    await websocket.send(json.dumps({
        "t": round(t_sim, 2),
        "grid": T.tolist()
    }))

    try:
        while True:
            T = step(T)
            t_sim += DT
            await websocket.send(json.dumps({
                "t": round(t_sim, 2),
                "grid": T.tolist()
            }))
            await asyncio.sleep(STEP_INTERVAL)
    except websockets.exceptions.ConnectionClosed:
        print("Client getrennt")

async def main():
    print(f"Server läuft auf ws://localhost:8765")
    print(f"Gitter: {GRID_N}x{GRID_N}, dt={DT}, alpha={ALPHA}")
    async with websockets.serve(handler, "localhost", 8765):
        await asyncio.Future()  # läuft ewig

if __name__ == "__main__":
    asyncio.run(main())
