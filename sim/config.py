"""
Alle Simulationsparameter an einer Stelle.

Werte sind dimensionslos. Sie sind so kalibriert, dass die Simulation
stabil läuft und die wesentliche Physik (Konvektion, Wolkenbildung,
Tropopause) realistisch erscheint.
"""

# --- Gitter ---
NY = 320             # Vertikale Zellen
NX = 640             # Horizontale Zellen (Seitenverhältnis 2:1)
DX = 1.0             # Zellgröße

# --- Zeitschritt ---
DT_MAX = 0.1         # Obergrenze
DT_MIN = 0.01        # Untergrenze (verhindert Stillstand)

# --- Diffusion ---
ALPHA = 0.08         # Wärmediffusivität
NU    = 0.02         # Viskosität

# --- Auftrieb ---
BETA = 0.25          # Auftriebsstärke (Boussinesq)

# --- Strahlung und Adiabatik ---
LAMBDA_RAD  = 0.008  # Strahlungsabkühlungsrate
GAMMA_ADIAB = 0.2    # Adiabatische Abkühlung pro Aufstiegsgeschwindigkeit

# --- Druckprojektion ---
PRESSURE_ITERATIONS = 200    # Gauss-Seidel-Iterationen pro Schritt

# --- Atmosphärisches Hintergrundprofil ---
H_TOTAL        = 15000   # Domänenhöhe in m
H_TROPO        = 11000   # Tropopausenhöhe in m
T_TOP          = 10.0    # T_BG am Tropopausenniveau
T_STRAT_OFFSET = 15.0    # Erwärmung in der Stratosphäre über T_TOP

# --- Boden ---
T_BODEN_MEAN = 60.0      # Mittlere Bodentemperatur
T_BODEN_AMP  = 35.0      # Amplitude des räumlich variierenden Bodenprofils

# --- Feuchte und Wolken ---
Q_SAT_BASE        = 0.5    # Maximale Sättigungsfeuchte (bei T_BODEN_MEAN)
Q_SAT_FALLOFF     = 5.0    # Steilheit q_sat(T): exp(-falloff * (1 - T/T_mean))
LATENT_HEAT       = 1.5    # Latente Wärmefreisetzung pro kondensiertem q
Q_GROUND_FRACTION = 0.6    # Bodenfeuchte als Anteil der dortigen Sättigung
RAIN_FACTOR       = 0.98   # Verbleibender Anteil c pro Schritt (Abregnen)

# --- WebSocket-Server ---
STEP_INTERVAL = 0.0001     # Sleep zwischen Updates (ermöglicht andere Tasks)
WS_HOST       = "localhost"
WS_PORT       = 8765
