import asyncio
import json
import numpy as np
import websockets

# --- Gitter ---
NY = 80
NX = 160
DT = 0.1
DX = 1.0
ALPHA = 0.08
NU = 0.02
BETA = 0.25
LAMBDA_RAD = 0.008
PRESSURE_ITER = 200
STEP_INTERVAL = 0.0001

# Feuchte
Q_BASE = 1
Q_SAT_BASE = 0.5
LATENT_HEAT = 1.5
GAMMA_ADIAB = 0.1  # pro Zelle, dimensionslos

# Boden
T_BODEN_MEAN = 60.0
T_BODEN_AMP  = 35.0

T_TOP     = 10.0
H_TOTAL   = 15000
H_TROPO   = 11000
TROPO_IDX = int(NY * (1 - H_TROPO / H_TOTAL))
T_STRAT   = T_TOP + 15.0

T_BG = np.zeros(NY)
for i in range(NY):
    # Höhe dieser Zelle in Metern (0=unten, H_TOTAL=oben)
    h = H_TOTAL * (NY - 1 - i) / (NY - 1)
    if h <= H_TROPO:
        # Troposphäre: linear von T_BODEN_MEAN*0.85 unten bis T_TOP bei Tropopause
        t = h / H_TROPO
        T_BG[i] = T_BODEN_MEAN * 0.85 * (1 - t) + T_TOP * t
    else:
        # Stratosphäre: smooth von T_TOP bis T_STRAT
        t = (h - H_TROPO) / (H_TOTAL - H_TROPO)
        # Kubische Interpolation - kein Knick
        t_smooth = t * t * (3 - 2 * t)
        T_BG[i] = T_TOP + t_smooth * (T_STRAT - T_TOP)

# --- Zufälliges Bodenprofil ---
def make_boden(seed=42):
    rng = np.random.default_rng(seed)
    j = np.arange(NX)
    T = np.full(NX, T_BODEN_MEAN, dtype=float)
    n_waves = 9
    for _ in range(n_waves):
        k   = rng.uniform(1.5, 6.0) * 2 * np.pi / NX
        phi = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.3, 1.0) * T_BODEN_AMP / n_waves
        T  += amp * np.sin(k * j + phi)
    return T

# --- Startzustand ---
# Wir simulieren T' = T - T_BG (Anomalie)
# T_BG bleibt statisch, nur T' wird transportiert
def init():
    # T' startet bei 0 überall - keine Anomalie
    Tp = np.zeros((NY, NX))
    vx = np.zeros((NY, NX))
    vy = np.zeros((NY, NX))
    p  = np.zeros((NY, NX))
    q  = np.zeros((NY, NX))
    c  = np.zeros((NY, NX))

    boden = make_boden()

    for i in range(NY):
        q_sat_approx = Q_SAT_BASE * np.exp(-3.0 * (1 - T_BG[i] / T_BODEN_MEAN))
        q[i, :] = q_sat_approx * 0.3

    # Bodenrandbedingung: T' = boden - T_BG[-1]
    Tp[-1, :] = boden - T_BG[-1]

    return Tp, vx, vy, p, q, c, boden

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
    F_new[0, :]  = F_new[1, :]
    F_new[-1, :] = F_new[-2, :]
    F_new[:, 0]  = F_new[:, -2]
    F_new[:, -1] = F_new[:, 1]
    return F_new

# --- Semi-Lagrange Advektion ---
def advect(F, vx, vy, dt):
    rows, cols = np.meshgrid(np.arange(NY), np.arange(NX), indexing='ij')
    src_row = np.clip(rows - dt * vy / DX, 0, NY - 1.001)
    src_col = (cols - dt * vx / DX) % NX
    src_col = np.clip(src_col, 0, NX - 1.001)
    r0 = src_row.astype(int);  r1 = np.clip(r0 + 1, 0, NY - 1)
    c0 = src_col.astype(int);  c1 = c0 + 1
    c1 = c1 % NX
    dr = src_row - r0;  dc = src_col - c0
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

# --- Poisson ---
def pressure_solve(vx, vy):
    p = np.zeros((NY, NX))
    div = np.zeros((NY, NX))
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

# --- Kondensation (basiert auf T_absolut = T' + T_BG) ---
def condense(Tp, q, c):
    T_abs = Tp + T_BG[:, np.newaxis]
    q_sat = Q_SAT_BASE * np.exp(-5.0 * (1 - T_BG[:, np.newaxis] / T_BODEN_MEAN))
    q_sat = np.clip(q_sat, 0, 1)
    excess = np.maximum(q - q_sat, 0)
    # Latente Wärme geht in T' (Anomalie)
    Tp_new = Tp + LATENT_HEAT * excess
    q_new  = q - excess
    c_new  = c + excess
    return Tp_new, q_new, c_new

# --- Ein Simulationsschritt ---
def step(Tp, vx, vy, p, q, c, boden):
    dt = cfl_dt(vx, vy)

    # 1. Auftrieb: T' ist direkt die Anomalie relativ zu T_BG
    buoyancy = BETA * Tp + 0.1 * BETA * (q - q.mean())
    vy = vy - buoyancy * dt

    # 2. Viskosität
    vx = diffuse(vx, NU, dt)
    vy = diffuse(vy, NU, dt)

    # 3. Advektion v
    vx = advect(vx, vx, vy, dt)
    vy = advect(vy, vx, vy, dt)

    # 4. Randbedingungen v
    vy[0, :]  = 0;  vy[-1, :] = 0
    vx[0, :]  = vx[1, :];   vx[-1, :] = vx[-2, :]
    vx[:, 0]  = vx[:, -2];  vx[:, -1] = vx[:, 1]
    vy[:, 0]  = vy[:, -2];  vy[:, -1] = vy[:, 1]

    # 5. Druckkorrektur
    p  = pressure_solve(vx, vy)
    vx, vy = subtract_gradient(vx, vy, p)

    # 6. Advektion T', q
    Tp = advect(Tp, vx, vy, dt)
    q  = advect(q,  vx, vy, dt)

    # 6b. Adiabatische Abkühlung beim Aufstieg
    # vy negativ = aufsteigend, Luft kühlt ab
    Tp += GAMMA_ADIAB * vy * dt  # vy negativ -> Tp nimmt ab beim Aufstieg

    # 7. Diffusion T'
    Tp = diffuse(Tp, ALPHA, dt)

    # 8. Strahlungsabkühlung: T' relaxiert gegen 0 (nicht gegen T_BG)
    height_factor = np.linspace(1.5, 0.5, NY)[:, np.newaxis]
    Tp -= LAMBDA_RAD * Tp * dt * height_factor

    # 9. Periodische Seiten
    for F in [Tp, q, c]:
        F[:, 0]  = F[:, -2]
        F[:, -1] = F[:, 1]

    # 10. Kondensation
    Tp, q, c = condense(Tp, q, c)

    # 11. Wolkenwasser abregnen
    c *= 0.98

    # 12. Bodenrandbedingungen
    Tp[-1, :] = boden - T_BG[-1]  # T' am Boden
    q_sat_boden = Q_SAT_BASE * boden / T_BODEN_MEAN
    q[-1, :]  = np.clip(q_sat_boden * 0.3, 0, 1)
    c[-1, :]  = 0.0

    # 13. Begrenzen
    q  = np.clip(q,  0, 1)
    c  = np.clip(c,  0, 1)

    return Tp, vx, vy, p, q, c, dt

# --- Vektorfeld ausdünnen ---
def sample_vectors(vx, vy, stride=8):
    arrows = []
    for i in range(0, NY, stride):
        for j in range(0, NX, stride):
            arrows.append([i, j, float(vx[i,j]), float(vy[i,j])])
    return arrows

# --- WebSocket Handler ---
async def handler(websocket):
    print("Client verbunden")
    Tp, vx, vy, p, q, c, boden = init()
    t_sim = 0.0
    try:
        while True:
            Tp, vx, vy, p, q, c, dt = step(Tp, vx, vy, p, q, c, boden)
            t_sim += dt

            # Darstellung: T_abs = T' + T_BG, normiert auf 0-1
            T_display = (Tp + T_BG[:, np.newaxis])
            T_norm = np.clip(T_display / T_BODEN_MEAN, 0, 1).tolist()

            await websocket.send(json.dumps({
                "t":      round(t_sim, 2),
                "dt":     round(dt, 4),
                "ny":     NY,
                "nx":     NX,
                "grid":   T_norm,
                "clouds": c.tolist(),
                "arrows": sample_vectors(vx, vy, stride=8),
            }))
            await asyncio.sleep(STEP_INTERVAL)
    except websockets.exceptions.ConnectionClosed:
        print("Client getrennt")

async def main():
    print(f"Server läuft auf ws://localhost:8765")
    print(f"Gitter: {NX}x{NY}")
    print(f"T_BG: {T_BG[0]:.1f} (oben) -> {T_BG[-1]:.1f} (unten), Tropopause bei Zeile {TROPO_IDX}")
    async with websockets.serve(handler, "localhost", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())