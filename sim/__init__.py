"""
Atmosphärische Konvektionssimulation in 2D mit Wolkenbildung.

Boussinesq-Konvektion mit feuchter Luft, Kondensation, latenter
Wärmefreisetzung und Tropopausen-Inversion. Inkompressibilität über
Druckprojektion, semi-Lagrange-Advektion.

Architektur:
    config         - Alle Parameter
    profiles       - Statische Profile T_BG, boden
    state          - Zustandscontainer
    diffusion      - Wärme-/Impulsdiffusion (numerischer Operator)
    advection      - Semi-Lagrange-Advektion (numerischer Operator)
    pressure       - Druckprojektion / Inkompressibilität
    cfl            - Adaptive Zeitschrittweite
    buoyancy       - Boussinesq-Auftrieb (physikalischer Effekt)
    adiabatic      - Adiabatische Abkühlung
    radiation      - Strahlungsabkühlung
    condensation   - Kondensation und Niederschlag
    boundary       - Randbedingungen
    step           - Orchestrator (ein Zeitschritt)
    server         - WebSocket-Server
"""
