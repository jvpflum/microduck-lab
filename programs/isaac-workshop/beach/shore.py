"""The shape of the beach. Shared by the fluid simulation and the scene, so the water and the sand agree.

Metres. x runs from the sea (negative) to the land, y along the shore, z up. Still water is z = 0, its edge is near x = 0.
Everything under water repeats every WY metres along the shore, like the simulation."""
import os
import numpy as np
WY = 8.0          # width of the simulated strip; it repeats
DEPTH = .80       # water depth over the flat part
BAR = float(os.environ.get('BAR', .28)); BARX = float(os.environ.get('BARX', -5.0)); PEEL = float(os.environ.get('PEEL', 1.4))   # water depth on the sand bar, where the steep rise to it ends, and how far it bends along the shore
def _profile():
    x = np.arange(-40, 60, .01)
    rise = 1 / 5.5; toe = BARX - (DEPTH - BAR) / rise; s = np.where(x < toe, 0, np.where(x < BARX, rise, np.where(x < -.4, (BAR - .06) / (-.4 - BARX), np.where(x < 2.8, 1 / 7, np.where(x < 14, 1 / 45, 1 / 22)))))
    k = np.exp(-.5 * (np.arange(-150, 151) * .01 / .35) ** 2); s = np.convolve(s, k / k.sum(), 'same'); s[:200] = 0; s[-200:] = 1 / 22
    z = np.cumsum(s) * .01; return x, z - np.interp(-20, x, z) - DEPTH
_X, _Z = _profile()
def bed(x, y):
    """Sand height without small detail. A shallow tongue at y = 0 makes the wave break there first and peel both ways."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); c = np.cos(2 * np.pi * y / WY)
    sea = np.clip((-.8 - x) / 2.0, 0, 1) * np.clip((x + 9.0) / 2.0, 0, 1); face = np.exp(-((x - .9) / 1.1) ** 2)
    return np.interp(x + PEEL * c * sea + .10 * np.cos(4 * np.pi * y / WY + .6) * face, _X, _Z)
