"""The shape of the beach. Shared by the fluid simulation and the scene, so the water and the sand agree.

Metres. x runs from the sea (negative) to the land, y along the shore, z up. Still water is z = 0, its edge is near x = 0.
Everything under water repeats every WY metres along the shore, like the simulation."""
import os
import numpy as np
WY = 24.2         # width of the simulated strip; the copies of it are hidden behind the headlands
DEPTH = .80       # water depth over the flat part
BAR = float(os.environ.get('BAR', .28)); BARX = float(os.environ.get('BARX', -5.0)); PEEL = float(os.environ.get('PEEL', 1.4))   # water depth on the sand bar, where the steep rise to it ends, and how far it bends along the shore
def _profile():
    x = np.arange(-40, 60, .01)
    rise = 1 / float(os.environ.get("RISE", 5.5)); toe = BARX - (DEPTH - BAR) / rise; s = np.where(x < toe, 0, np.where(x < BARX, rise, np.where(x < -.4, (BAR - .06) / (-.4 - BARX), np.where(x < 2.8, 1 / 7, np.where(x < 14, 1 / 45, 1 / 22)))))
    k = np.exp(-.5 * (np.arange(-150, 151) * .01 / .35) ** 2); s = np.convolve(s, k / k.sum(), 'same'); s[:200] = 0; s[-200:] = 1 / 22
    z = np.cumsum(s) * .01; return x, z - np.interp(-20, x, z) - DEPTH
_X, _Z = _profile()
# tongues of shallow sand: where they are along the shore and how far out they reach. Uneven, so no two peaks break alike
_Y = np.array([float(v) for v in os.environ.get('TONGUES', '-9.3,0,6.9').split(',')]); _S = np.array([float(v) for v in os.environ.get('TSTR', '1.30,1.0,.62').split(',')])
BARV = float(os.environ.get('BARV', 0.)); BARW = float(os.environ.get('BARW', .9))   # v5: how much shallower the bar is over a tongue (deeper between them), and how wide that hump is
_yy = np.linspace(-WY / 2, WY / 2, 2421)
def _per(v):   # smooth periodic curve through the tongues
    y = np.r_[_Y - WY, _Y, _Y + WY]; v = np.tile(v, 3); k = np.searchsorted(y, _yy, 'right') - 1; t = (_yy - y[k]) / (y[k + 1] - y[k]); t = t * t * (3 - 2 * t); return v[k] * (1 - t) + v[k + 1] * t
def _phase():
    y = np.r_[_Y - WY, _Y, _Y + WY]; k = np.searchsorted(y, _yy, 'right') - 1; return np.cos(2 * np.pi * (_yy - y[k]) / (y[k + 1] - y[k]))
_C = _phase() * _per(_S)
def tongue(y): return np.interp(np.mod(np.asarray(y, float) + WY / 2, WY) - WY / 2, _yy, _C)
def swell(y):
    """how the incoming wave varies along the shore: its height factor, and how late it is (seconds)"""
    t = 2 * np.pi * np.asarray(y, float) / WY; return 1 + .07 * np.cos(t - .5) + .06 * np.cos(2 * t + 2.2) + .03 * np.cos(5 * t + .4), .20 * np.sin(t) + .07 * np.sin(3 * t + .5)
def bed(x, y):
    """Sand height without small detail. The wave breaks first over the shallow tongues and peels away from them."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); t = 2 * np.pi * y / WY; c = tongue(y)
    sea = np.clip((-.8 - x) / 2.0, 0, 1) * np.clip((x + 9.0) / 2.0, 0, 1); face = np.exp(-((x - .9) / 1.1) ** 2)
    z = np.interp(x + PEEL * c * sea + (.09 * np.cos(6 * t + .6) + .06 * np.cos(11 * t + 2.) + .07 * np.sin(2 * t + 1.)) * face, _X, _Z)
    if BARV: z = z + BARV * c * np.exp(-((x - BARX - .35 * BARW) / BARW) ** 2)   # a reef-like shelf over the tongues makes the wave plunge there; between them it only spills
    return z
