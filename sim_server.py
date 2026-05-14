import asyncio
import json
import numpy as np
import websockets

# --- Parameter ---
GRID_N        = 100
ALPHA         = 0.1
DT            = 0.1    # maximaler Zeitschritt - CFL kann ihn verkleinern
DX            = 1.0
BETA          = 0.3
NU            = 0.02
PRESSURE_ITER = 200
STEP_INTERVAL = 0.001

# --- Startzustand ---
def init():
    T  = np.zeros((GRID_N, GRID_N))
    vx = np.zeros((GRID_N, GRID_N))
    vy = np.zeros((GRID_N, GRID_N))
    p  = np.zeros((GRID_N, GRID_N))
    T[GRID_N - 4, GRID_N // 2] = 80.0
    return T, vx, vy, p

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
    F_new[:, 0]  = F_new[:, 1]
    F_new[:, -1] = F_new[:, -2]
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

# --- Selbstadvektion: (v*grad)v mit zentralen Differenzen ---
def self_advect(vx, vy, dt):
    vx_new = vx.copy()
    vy_new = vy.copy()
    dvx_dx = (vx[1:-1, 2:] - vx[1:-1, 0:-2]) / (2*DX)
    dvx_dy = (vx[2:,   1:-1] - vx[0:-2, 1:-1]) / (2*DX)
    dvy_dx = (vy[1:-1, 2:] - vy[1:-1, 0:-2]) / (2*DX)
    dvy_dy = (vy[2:,   1:-1] - vy[0:-2, 1:-1]) / (2*DX)
    vx_new[1:-1, 1:-1] -= dt * (vx[1:-1,1:-1] * dvx_dx + vy[1:-1,1:-1] * dvx_dy)
    vy_new[1:-1, 1:-1] -= dt * (vx[1:-1,1:-1] * dvy_dx + vy[1:-1,1:-1] * dvy_dy)
    return vx_new, vy_new

# --- CFL-adaptiver Zeitschritt ---
def cfl_dt(vx, vy):
    v_max = np.sqrt(vx**2 + vy**2).max()
    if v_max > 1e-6:
        return float(np.clip(0.5 * DX / v_max, 0.005, DT))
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
        p_new[:, 0]  = p_new[:, 1]
        p_new[:, -1] = p_new[:, -2]
        p = p_new
    return p

# --- Gradientenkorrektur ---
def subtract_gradient(vx, vy, p):
    vx_new = vx.copy()
    vy_new = vy.copy()
    vx_new[1:-1, 1:-1] -= (p[1:-1, 2:] - p[1:-1, 0:-2]) / (2*DX)
    vy_new[1:-1, 1:-1] -= (p[2:, 1:-1] - p[0:-2, 1:-1]) / (2*DX)
    return vx_new, vy_new

# --- Ein Simulationsschritt ---
def step(T, vx, vy, p):
    dt = cfl_dt(vx, vy)
    T_mean = T.mean()

    # 1. Auftrieb
    vy = vy - BETA * (T - T_mean) * dt

    # 2. Viskosität
    vx = diffuse(vx, NU, dt)
    vy = diffuse(vy, NU, dt)

    # 3. Selbstadvektion (v*grad)v - nichtlinearer Term
    vx = advect(vx, vx, vy, dt)
    vy = advect(vy, vx, vy, dt)

    # 4. Free-slip Rand vor Druckkorrektur
    vy[0, :]  = 0;  vy[-1, :] = 0
    vx[:, 0]  = 0;  vx[:, -1] = 0
    vx[0, :]  = vx[1, :];   vx[-1, :] = vx[-2, :]
    vy[:, 0]  = vy[:, 1];   vy[:, -1] = vy[:, -2]

    # 5. Druckkorrektur: erzwinge div(v) = 0
    p  = pressure_solve(vx, vy)
    vx, vy = subtract_gradient(vx, vy, p)

    # v begrenzen
    v_mag = np.sqrt(vx**2 + vy**2)
    v_limit = 5.0
    mask = v_mag > v_limit
    vx[mask] = vx[mask] / v_mag[mask] * v_limit
    vy[mask] = vy[mask] / v_mag[mask] * v_limit

    # 6. Advektion T
    T = advect(T, vx, vy, dt)

    # 7. Diffusion T
    T = diffuse(T, ALPHA, dt)

    # 8. Randbedingungen T: oben/unten kalt
    T[0, :]  = 0.0
    T[-1, :] = 0.0

    # 9. Hotspot dauerhaft
    T[GRID_N - 4, GRID_N // 2] = 80.0

    return T, vx, vy, p, dt

# --- Vektorfeld ausdünnen ---
def sample_vectors(vx, vy, stride=4):
    arrows = []
    for i in range(0, GRID_N, stride):
        for j in range(0, GRID_N, stride):
            arrows.append([i, j, float(vx[i,j]), float(vy[i,j])])
    return arrows

# --- WebSocket Handler ---
async def handler(websocket):
    print("Client verbunden")
    T, vx, vy, p = init()
    t_sim = 0.0
    try:
        while True:
            T, vx, vy, p, dt = step(T, vx, vy, p)
            t_sim += dt
            await websocket.send(json.dumps({
                "t":      round(t_sim, 2),
                "dt":     round(dt, 4),
                "grid":   T.tolist(),
                "arrows": sample_vectors(vx, vy, stride=4)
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