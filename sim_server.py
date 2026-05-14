import asyncio
import json
import numpy as np
import websockets

# --- Gitter: 2:1 Breite:Höhe ---
NY = 80  # Höhe
NX = 160  # Breite = 2 * NY

DT = 0.1
DX = 1.0
ALPHA = 0.08
NU = 0.02
BETA = 0.25
LAMBDA_RAD = 0.008
PRESSURE_ITER = 200
STEP_INTERVAL = 0.005

# Feuchte
Q_BASE = 1
Q_SAT_BASE = 0.5  # niedriger = leichter kondensieren
LATENT_HEAT = 1.5

# Boden
T_BODEN_MEAN = 60.0
T_BODEN_AMP = 35.0

GAMMA = 0.02  # adiabatischer Temperaturgradient pro Gitterzelle

# --- Zufälliges Bodenprofil (Breite NX) ---
def make_boden(seed=42):
    rng = np.random.default_rng(seed)
    j = np.arange(NX)
    T = np.full(NX, T_BODEN_MEAN, dtype=float)
    n_waves = 9
    for _ in range(n_waves):
        k = rng.uniform(1.5, 6.0) * 2 * np.pi / NX
        phi = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.3, 1.0) * T_BODEN_AMP / n_waves
        T += amp * np.sin(k * j + phi)
    return T


# --- Startzustand ---
def init():
    T = np.zeros((NY, NX))
    vx = np.zeros((NY, NX))
    vy = np.zeros((NY, NX))
    p = np.zeros((NY, NX))
    q = np.zeros((NY, NX))
    c = np.zeros((NY, NX))

    boden = make_boden()

    for i in range(NY):
        frac = i / (NY - 1)
        q[i, :] = Q_BASE * frac  # linear von 0 oben bis Q_BASE unten
        T_approx = T_BODEN_MEAN * frac * 0.3
        q_sat_approx = Q_SAT_BASE * T_approx / T_BODEN_MEAN
        q[i, :] = q_sat_approx * 0.5  # 50% der Sättigung - deutlich unter Schwelle

    T[-1, :] = boden
    return T, vx, vy, p, q, c, boden


# --- Diffusion (periodisch links/rechts) ---
def diffuse(F, coeff, dt):
    F_new = F.copy()
    F_new[1:-1, 1:-1] = F[1:-1, 1:-1] + coeff * dt / DX**2 * (
        F[0:-2, 1:-1] + F[2:, 1:-1] + F[1:-1, 0:-2] + F[1:-1, 2:] - 4 * F[1:-1, 1:-1]
    )
    F_new[0, :] = F_new[1, :]
    F_new[-1, :] = F_new[-2, :]
    F_new[:, 0] = F_new[:, -2]
    F_new[:, -1] = F_new[:, 1]
    return F_new


# --- Semi-Lagrange Advektion ---
def advect(F, vx, vy, dt):
    rows, cols = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")
    src_row = np.clip(rows - dt * vy / DX, 0, NY - 1.001)
    # Periodisch in x: modulo statt clip
    src_col = (cols - dt * vx / DX) % NX
    src_col = np.clip(src_col, 0, NX - 1.001)
    r0 = src_row.astype(int)
    r1 = np.clip(r0 + 1, 0, NY - 1)
    c0 = src_col.astype(int)
    c1 = c0 + 1
    # Periodischer Wrap in x
    c1 = c1 % NX
    dr = src_row - r0
    dc = src_col - c0
    return (
        (1 - dr) * (1 - dc) * F[r0, c0]
        + (1 - dr) * dc * F[r0, c1]
        + dr * (1 - dc) * F[r1, c0]
        + dr * dc * F[r1, c1]
    )


# --- CFL ---
def cfl_dt(vx, vy):
    v_max = np.sqrt(vx**2 + vy**2).max()
    if v_max > 1e-6:
        return float(np.clip(0.5 * DX / v_max, 0.01, DT))
    return DT


# --- Poisson-Löser ---
def pressure_solve(vx, vy):
    p = np.zeros((NY, NX))
    div = np.zeros((NY, NX))
    div[1:-1, 1:-1] = (vx[1:-1, 2:] - vx[1:-1, 0:-2]) / (2 * DX) + (
        vy[2:, 1:-1] - vy[0:-2, 1:-1]
    ) / (2 * DX)
    for _ in range(PRESSURE_ITER):
        p_new = p.copy()
        p_new[1:-1, 1:-1] = (
            p[0:-2, 1:-1]
            + p[2:, 1:-1]
            + p[1:-1, 0:-2]
            + p[1:-1, 2:]
            - DX**2 * div[1:-1, 1:-1]
        ) / 4.0
        p_new[0, :] = p_new[1, :]
        p_new[-1, :] = p_new[-2, :]
        p_new[:, 0] = p_new[:, -2]
        p_new[:, -1] = p_new[:, 1]
        p = p_new
    return p


# --- Gradientenkorrektur ---
def subtract_gradient(vx, vy, p):
    vx_new = vx.copy()
    vy_new = vy.copy()
    vx_new[1:-1, 1:-1] -= (p[1:-1, 2:] - p[1:-1, 0:-2]) / (2 * DX)
    vy_new[1:-1, 1:-1] -= (p[2:, 1:-1] - p[0:-2, 1:-1]) / (2 * DX)
    return vx_new, vy_new


# --- Kondensation ---
def condense(T, q, c):
    q_sat = np.clip(Q_SAT_BASE * T / T_BODEN_MEAN, 0, 1)
    excess = np.maximum(q - q_sat, 0)
    if excess.max() > 0:
        idx = np.unravel_index(excess.argmax(), excess.shape)
        print(f"Kondensation: i={idx[0]} excess={excess.max():.4f} q={q[idx]:.3f} q_sat={q_sat[idx]:.3f} T={T[idx]:.1f}")
    T_new = T + LATENT_HEAT * excess
    q_new = q - excess
    c_new = c + excess
    return T_new, q_new, c_new

# --- Ein Simulationsschritt ---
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

    # 4. Randbedingungen v
    vy[0, :] = 0
    vy[-1, :] = 0
    vx[0, :] = vx[1, :]
    vx[-1, :] = vx[-2, :]
    vx[:, 0] = vx[:, -2]
    vx[:, -1] = vx[:, 1]
    vy[:, 0] = vy[:, -2]
    vy[:, -1] = vy[:, 1]

    # 5. Druckkorrektur
    p = pressure_solve(vx, vy)
    vx, vy = subtract_gradient(vx, vy, p)

    # 6. Advektion T, q, c
    T = advect(T, vx, vy, dt)
    q = advect(q, vx, vy, dt)
    # c = advect(c, vx, vy, dt)

    # 7. Diffusion T
    T = diffuse(T, ALPHA, dt)

    # 8. Strahlungsabkühlung
    height_factor = np.linspace(1.5, 0.5, NY)[:, np.newaxis]
    T -= LAMBDA_RAD * T * dt * height_factor

    # 9. Periodische Seiten T, q, c
    for F in [T, q, c]:
        F[:, 0] = F[:, -2]
        F[:, -1] = F[:, 1]

    # 10. Kondensation - akkumuliert c
    T, q, c = condense(T, q, c)

    # 11. Wolkenwasser: langsam abregnen
    c *= 0.98

    # Schritt 12: Bodenrandbedingungen
    T[-1, :] = boden
    q_sat_boden = Q_SAT_BASE * boden / T_BODEN_MEAN
    q[-1, :] = np.clip(q_sat_boden * 0.95, 0, 1)  # knapp unter Sättigung
    c[-1, :] = 0.0

    # 13. Begrenzen
    q = np.clip(q, 0, 1)
    c = np.clip(c, 0, 1)

    return T, vx, vy, p, q, c, dt


# --- Vektorfeld ausdünnen ---
def sample_vectors(vx, vy, stride=8):
    arrows = []
    for i in range(0, NY, stride):
        for j in range(0, NX, stride):
            arrows.append([i, j, float(vx[i, j]), float(vy[i, j])])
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
            await websocket.send(
                json.dumps(
                    {
                        "t": round(t_sim, 2),
                        "dt": round(dt, 4),
                        "ny": NY,
                        "nx": NX,
                        "grid": T.tolist(),
                        "clouds": c.tolist(),
                        "arrows": sample_vectors(vx, vy, stride=8),
                    }
                )
            )
            await asyncio.sleep(STEP_INTERVAL)
    except websockets.exceptions.ConnectionClosed:
        print("Client getrennt")


async def main():
    print(f"Server läuft auf ws://localhost:8765")
    print(f"Gitter: {NX}x{NY} (Breite x Höhe)")
    async with websockets.serve(handler, "localhost", 8765):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
