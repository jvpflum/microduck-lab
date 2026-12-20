"""v5 sand: real grains. One tile is 0.25 m at 4096 px, so a pixel is 0.06 mm and a grain of 0.2 to 0.45 mm is 3 to 7 px across.
Each grain is a little dome with its own colour (beige quartz, clear quartz, dark heavy minerals, pink feldspar, shell), the gaps
between them are shaded, and some grains are flat, glassy facets that catch the low sun (sand_glint: xy = facet tilt, z = which grains).
Also a coarse version for the troughs of wind ripples, and a fine packed version for the castle.  python textures5.py"""
import numpy as np, os
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
os.makedirs('tex', exist_ok=True)
def png(n, x, bits=8):
    Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)).save('tex/%s.png' % n)
def nor(h, k):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k; v = np.dstack([-gx, gy, np.ones_like(h)]); return v / np.linalg.norm(v, axis=2)[..., None]
PAL = [((.76, .66, .52), .40), ((.70, .60, .46), .20), ((.82, .74, .61), .12), ((.92, .90, .85), .09), ((.60, .55, .48), .05), ((.20, .18, .17), .035), ((.80, .52, .42), .04), ((.95, .92, .86), .03), ((.48, .30, .20), .02)]
REF = np.asarray(Image.open('tex/sand_dif.png').convert('RGB'), np.float32).reshape(-1, 3).mean(0) / 255; print('old sand mean', REF, flush=True)
def grains(name, N=4096, tile=.25, rmm=(.10, .23), seed=1, gl=.05, dark=1., macro=.10, level=1.):
    r = np.random.default_rng(seed); px = tile / N; mean_r = np.mean(rmm) * 1e-3 / px   # mean radius in px
    n = int(N * N / (np.pi * mean_r ** 2) * .95); P = r.random((n, 2)) * N; R = r.uniform(*rmm, n) * 1e-3 / px; print(name, 'grains', n, 'mean radius px %.2f' % mean_r, flush=True)
    T = cKDTree(np.r_[P, P + (N, 0), P - (N, 0), P + (0, N), P - (0, N), P + (N, N), P - (N, N), P + (N, -N), P + (-N, N)] % (3 * N) if False else np.r_[P, P + (N, 0), P - (N, 0), P + (0, N), P - (0, N), P + (N, N), P - (N, N), P + (N, -N), P + (-N, N)])
    ii = np.arange(N, dtype=np.float32) + .5; H = np.zeros((N, N), np.float32); C = np.zeros((N, N, 3), np.float32); G = np.zeros((N, N, 3), np.float32)
    w = np.array([q[1] for q in PAL]); w = w / w.sum(); cols = np.array([q[0] for q in PAL]); ci = r.choice(len(PAL), n, p=w); jit = 1 + .025 * r.normal(size=(n, 3)) + .10 * r.normal(size=(n, 1)); gc = np.clip(cols[ci] * jit, 0, 1); gc[ci == 5] = cols[5] * (1 + .3 * r.normal(size=(int((ci == 5).sum()), 1))) * dark
    gm = (r.random(n) < gl) | ((ci == 3) & (r.random(n) < .35)); tilt = r.normal(size=(n, 2)) * .35
    for row in range(0, N, 256):   # nearest grain and second nearest, row block by block
        y, x = np.meshgrid(ii[row:row + 256], ii, indexing='ij'); q = np.c_[x.ravel(), y.ravel()]; d, k = T.query(q, 2, workers=-1); k0 = k[:, 0] % n; d1, d2 = d[:, 0], d[:, 1]; rr = R[k0]
        cell = .5 * (d1 + d2); ins = np.clip(1 - (d1 / np.minimum(rr, cell + .3)) ** 2, 0, 1); h = rr * np.sqrt(ins) - .35 * np.clip(1 - (d2 - d1) / 1.4, 0, 1)   # domes; a dark seam where two grains meet
        H[row:row + 256] = h.reshape(256, N); shade = .62 + .38 * np.sqrt(ins); C[row:row + 256] = (gc[k0] * shade[:, None]).reshape(256, N, 3)
        G[row:row + 256] = np.c_[.5 + .5 * tilt[k0, 0], .5 + .5 * tilt[k0, 1], gm[k0] * (ins > .25)].reshape(256, N, 3)
    f = np.fft.fftfreq(N) * N; K = np.hypot(*np.meshgrid(f, f)); lo = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(N, N))) * np.exp(-(K / 6) ** 2) * (K > .5))); lo /= lo.std(); mid = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(N, N))) * np.exp(-(K / 60) ** 2) * (1 - np.exp(-(K / 15) ** 2)))); mid /= mid.std()
    C = C * (1 + macro * lo[..., None] + .04 * mid[..., None]); C = C * (REF * level / C.reshape(-1, 3).mean(0))[None, None];   # same average colour as the v4 sand, so the light and the wet ramps still fit
    H = H + .5 * mid * mean_r * .3
    png(name + '_dif', C); png(name + '_nor', nor(H, .55) * .5 + .5); png(name + '_glint', G); return H, C
grains('sand5', rmm=(.10, .24), seed=1, gl=.04)
grains('sand5c', rmm=(.16, .42), seed=2, gl=.06, dark=1.3, level=.88)   # coarse, sorted into the ripple troughs: bigger grains, more dark minerals and shell
grains('castle5', rmm=(.07, .15), seed=3, gl=.02, macro=.04)   # packed fine and wet when it was built
print('TEX5 OK', flush=True)
