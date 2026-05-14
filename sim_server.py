import asyncio
import json
import numpy as np
import websockets

# --- Parameter ---
GRID_N        = 200
DT            = 0.1
DX            = 1.0
ALPHA         = 0.08   # thermische Diffusivität
NU            = 0.02   # Viskosität
BETA          = 0.25   # Auftriebskoeffizient
LAMBDA_RAD    = 0.008  # Strahlungsabkühlung pro Zeitschritt
PRESSURE_ITER = 200
STEP_INTERVAL = 0.005

# Feuchte
Q_BASE        = 0.9    # Basisfeuchte am Boden (0-1)
Q_SAT_BASE    = 0.6    # Sättigungsfeuchte bei T_boden_mean
LATENT_HEAT   = 1.5    # Faktor: latente Wärme pro kondensierter Einheit

# Boden
T_BODEN_MEAN  = 60.0   # mittlere Bodentemperatur
T_BODEN_AMP   = 35.0   # Amplitude der Schwankungen

# --- Zufälliges Bodenprofil ---
def make_boden(seed=42):
    rng = np.random.default_rng(seed)
    j = np.arange(GRID_N)
    T = np.full(GRID_N, T_BODEN_MEAN, dtype=float)
    # 4-6 Sinus-Wellen überlagern
    n_waves = 7
    for _ in range(n_waves):
        k = rng.uniform(1.5, 5.0) * 2 * np.pi / GRID_N  # höhere Wellenzahlen
        phi = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.3, 1.0) * T_BODEN_AMP / n_waves
        T  += amp * np.sin(k * j + phi)
    return T

# --- Startzustand ---
def init():
    T  = np.zeros((GRID_N, GRID_N))
    vx = np.zeros((GRID_N, GRID_N))
    vy = np.zeros((GRID_N, GRID_N))
    p  = np.zeros((GRID_N, GRID_N))
    q  = np.zeros((GRID_N, GRID_N))  # Feuchte
    c  = np.zeros((GRID_N, GRID_N))  # Wolkenwasser

    boden = make_boden()

    # Temperaturprofil: linear von Boden nach oben abnehmend
    for i in range(GRID_N):
        frac = i / (GRID_N - 1)  # 0 oben, 1 unten
        T[i, :] = boden * frac * 0.3  # schwacher Hintergrund

    # Bodenzeile
    T[-1, :] = boden

    # Feuchte: am Boden hoch, nach oben abnehmend
    for i in range(GRID_N):
        frac = i / (GRID_N - 1)
        q[i, :] = Q_BASE * frac

    return T, vx, vy, p, q, c, boden

# --- Diffusion ---
def diffuse(F, coeff, dt):
    F_new = F.copy()
    F_new[1:-1, 1:-1] = (
        F[1:-1, 1:-1]
        + coeff * dt / DX**2 * (
            F[0:-2, 1:-1] + F[2:, 1:-1]
          + F[1:-1, 0:-2] + F[1:-1, 2:]
          - 4 * F[1:-1, 1:-1]
        )
    )
    F_new[0, :]  = F_new[1, :]   # oben: Neumann bleibt
    F_new[-1, :] = F_new[-2, :]  # unten: Neumann bleibt
    F_new[:, 0]  = F_new[:, -2]  # links: periodisch
    F_new[:, -1] = F_new[:, 1]   # rechts: periodisch
    return F_new

# --- Semi-Lagrange Advektion ---
def advect(F, vx, vy, dt):
    N = GRID_N
    rows, cols = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    src_row = np.clip(rows - dt * vy / DX, 0, N - 1.001)
    src_col = np.clip(cols - dt * vx / DX, 0, N - 1.001)
    r0 = src_row.astype(int);  r1 = np.clip(r0 + 1, 0, N - 1)
    c0 = src_col.astype(int);  c1 = np.clip(c0 + 1, 0, N - 1)
    dr = src_row - r0;         dc = src_col - c0
    return (
        (1-dr)*(1-dc)*F[r0,c0] + (1-dr)*dc*F[r0,c1]
      +    dr *(1-dc)*F[r1,c0] +    dr *dc*F[r1,c1]
    )

# --- CFL ---
def cfl_dt(vx, vy):
    v_max = np.sqrt(vx**2 + vy**2).max()
    if v_max > 1e-6:
        return float(np.clip(0.5 * DX / v_max, 0.01, DT))
    return DT

# --- Poisson-Löser ---
def pressure_solve(vx, vy):
    p = np.zeros((GRID_N, GRID_N))
    div = np.zeros((GRID_N, GRID_N))
    div[1:-1, 1:-1] = (
        (vx[1:-1, 2:] - vx[1:-1, 0:-2]) / (2*DX)
      + (vy[2:, 1:-1] - vy[0:-2, 1:-1]) / (2*DX)
    )
    for _ in range(PRESSURE_ITER):
        p_new = p.copy()
        p_new[1:-1, 1:-1] = (
            p[0:-2, 1:-1] + p[2:, 1:-1]
          + p[1:-1, 0:-2] + p[1:-1, 2:]
          - DX**2 * div[1:-1, 1:-1]
        ) / 4.0
        p_new[0, :]  = p_new[1, :]
        p_new[-1, :] = p_new[-2, :]
        p_new[:, 0]  = p_new[:, -2]
        p_new[:, -1] = p_new[:, 1]
        p = p_new
    return p

# --- Gradientenkorrektur ---
def subtract_gradient(vx, vy, p):
    vx_new = vx.copy()
    vy_new = vy.copy()
    vx_new[1:-1, 1:-1] -= (p[1:-1, 2:] - p[1:-1, 0:-2]) / (2*DX)
    vy_new[1:-1, 1:-1] -= (p[2:, 1:-1] - p[0:-2, 1:-1]) / (2*DX)
    return vx_new, vy_new

# --- Kondensation ---
def condense(T, q):
    # Sättigungsfeuchte: linear mit T (vereinfacht)
    # q_sat = 0 bei T=0, Q_SAT_BASE bei T=T_BODEN_MEAN
    q_sat = np.clip(Q_SAT_BASE * T / T_BODEN_MEAN, 0, 1)

    # Überschuss kondensiert
    excess = np.maximum(q - q_sat, 0)

    # Latente Wärme erwärmt die Luft
    T_new = T + LATENT_HEAT * excess

    # Feuchte reduzieren
    q_new = q - excess

    # Wolkenwasser = frisch kondensierter Überschuss (gedämpft)
    c_new = excess

    return T_new, q_new, c_new

def step(T, vx, vy, p, q, c, boden):
    dt = cfl_dt(vx, vy)
    T_mean = T.mean()

    # 1. Auftrieb
    buoyancy = BETA * (T - T_mean) + 0.1 * BETA * (q - q.mean())
    vy = vy - buoyancy * dt

    # 2. Viskosität
    vx = diffuse(vx, NU, dt)
    vy = diffuse(vy, NU, dt)

    # 3. Advektion v
    vx = advect(vx, vx, vy, dt)
    vy = advect(vy, vx, vy, dt)

    # 4. Randbedingungen v: oben/unten free-slip, Seiten periodisch
    vy[0, :]  = 0;  vy[-1, :] = 0
    vx[0, :]  = vx[1, :];   vx[-1, :] = vx[-2, :]
    vx[:, 0]  = vx[:, -2];  vx[:, -1] = vx[:, 1]
    vy[:, 0]  = vy[:, -2];  vy[:, -1] = vy[:, 1]

    # 5. Druckkorrektur
    p  = pressure_solve(vx, vy)
    vx, vy = subtract_gradient(vx, vy, p)

    # 6. Advektion T und q
    T = advect(T, vx, vy, dt)
    q = advect(q, vx, vy, dt)

    # 7. Diffusion T
    T = diffuse(T, ALPHA, dt)

    # 8. Strahlungsabkühlung
    height_factor = np.linspace(1.5, 0.5, GRID_N)[:, np.newaxis]
    T -= LAMBDA_RAD * T * dt * height_factor

    # 9. Seiten periodisch für T und q
    T[:, 0]  = T[:, -2];  T[:, -1] = T[:, 1]
    q[:, 0]  = q[:, -2];  q[:, -1] = q[:, 1]

    # 10. Kondensation
    T, q, c = condense(T, q)

    # 11. Wolkenwasser zerfällt
    c *= 0.97  # war 0.92 - langsamer abregnen

    # 12. Bodenrandbedingungen
    T[-1, :] = boden
    q[-1, :] = Q_BASE

    # 13. Feuchte begrenzen
    q = np.clip(q, 0, 1)

    return T, vx, vy, p, q, c, dt

# --- Vektorfeld ausdünnen ---
def sample_vectors(vx, vy, stride=5):
    arrows = []
    for i in range(0, GRID_N, stride):
        for j in range(0, GRID_N, stride):
            arrows.append([i, j, float(vx[i,j]), float(vy[i,j])])
    return arrows

# --- WebSocket Handler ---
async def handler(websocket):
    print("Client verbunden")
    T, vx, vy, p, q, c, boden = init()
    t_sim = 0.0
    try:
        while True:
            T, vx, vy, p, q, c, dt = step(T, vx, vy, p, q, c, boden)
            t_sim += dt
            await websocket.send(json.dumps({
                "t":      round(t_sim, 2),
                "dt":     round(dt, 4),
                "grid":   T.tolist(),
                "clouds": c.tolist(),
                "arrows": sample_vectors(vx, vy, stride=5)
            }))
            await asyncio.sleep(STEP_INTERVAL)
    except websockets.exceptions.ConnectionClosed:
        print("Client getrennt")

async def main():
    print(f"Server läuft auf ws://localhost:8765")
    async with websockets.serve(handler, "localhost", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())