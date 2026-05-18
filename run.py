"""
Einstiegspunkt für die Simulation.

Start:
    python run.py

Browser:
    index.html öffnen
"""

import asyncio

from sim.server import main


if __name__ == "__main__":
    asyncio.run(main())
