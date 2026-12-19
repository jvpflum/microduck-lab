"""The open sea, and what the simulated water needs to be rendered: one welded surface, foam, spray, wet sand and caustics."""
import math, numpy as np, shore
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
G = 9.81; XO = -10.2; AB = np.array((2.4, .42, .20))     # where the simulation hands over to the open sea; absorption per metre
class Ocean:
    """Tessendorf's FFT ocean with a JONSWAP spectrum and choppy crests. One periodic patch, split into chop and ripples."""
    def __init__(s, N=2048, L=40., wind=3.6, fetch=900., depth=.8, toward=math.radians(12), t=40., seed=3, chop=.85):
        r = np.random.default_rng(seed); k1 = np.fft.fftfreq(N, L / N) * 2 * math.pi; KX, KY = np.meshgrid(k1, k1, indexing='ij'); K = np.hypot(KX, KY); K[0, 0] = 1e-6; w = np.sqrt(G * K * np.tanh(K * depth)); wp = 22 * (G * G / (wind * fetch)) ** (1 / 3); al = .076 * (wind ** 2 / (fetch * G)) ** .22
        sg = np.where(w <= wp, .07, .09); S = al * G * G / w ** 5 * np.exp(-1.25 * (wp / w) ** 4) * 3.3 ** np.exp(-((w - wp) ** 2) / (2 * sg ** 2 * wp ** 2)); dwdk = G * (np.tanh(K * depth) + K * depth / np.cosh(np.minimum(K * depth, 50)) ** 2) / (2 * w); th = np.arctan2(KY, KX) - toward; D = np.where(np.cos(th) > 0, 2 / math.pi * np.cos(th) ** 2, 0) + .02
        A = np.sqrt(2 * S * D * dwdk / K) * (2 * math.pi / L) * np.exp(-(K / 170) ** 2); A[0, 0] = 0; h0 = (r.normal(size=(N, N)) + 1j * r.normal(size=(N, N))) / math.sqrt(2) * A / math.sqrt(2); hc = np.conj(np.roll(h0[::-1, ::-1], 1, (0, 1))); H = h0 * np.exp(-1j * w * t) + hc * np.exp(1j * w * t)
        s.L, s.N = L, N; lo = np.exp(-(K / 11.) ** 2); f = lambda q: np.real(np.fft.ifft2(q)) * N * N; s.maps = [[f(H * q), f(-1j * KX / K * H * q) * chop, f(-1j * KY / K * H * q) * chop] for q in (lo, 1 - lo)]; print('[sea] significant height: chop %.3f m, ripples %.3f m' % tuple(4 * m[0].std() for m in s.maps), flush=True)
    def at(s, x, y, k): c = np.stack([np.ravel(x), np.ravel(y)]) / s.L * s.N; return [map_coordinates(m, c, order=1, mode='grid-wrap').reshape(np.shape(x)).astype(np.float32) for m in s.maps[k]]
def ramp(x, a, b): t = np.clip((np.asarray(x) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def nrm(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n = np.stack([sum(np.bincount(f[:, i], c[:, k], len(v)) for i in range(3)) for k in range(3)], 1); return (n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)).astype(np.float32)
def smooth(V, F, free, n=8):
    """Taubin smoothing: takes the steps of the simulation grid out of the surface without shrinking it"""
    i, j = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]; A = coo_matrix((np.ones(2 * len(i), np.float32), (np.r_[i, j], np.r_[j, i])), (len(V),) * 2).tocsr(); d = np.maximum(np.asarray(A.sum(1)), 1); V = V.copy()
    for _ in range(n):
        for k in (.55, -.58): V += k * (A @ V / d - V) * free[:, None]
    return V
def load(path): return dict(np.load(path))
def foam_field(q, h=.018):   # share of the surface under foam, from the white-water particles that are at the surface
    p, l, ph = q['wp'], q['wl'].astype(np.float32), q['wphi'].astype(np.float32); ok = (ph < .9) & (ph > -1.6); p, l = p[ok], l[ok]; n = np.array([(4 - XO) / h, shore.WY / h, 1.9 / h]).astype(int); i = ((p - np.array((XO, -shore.WY / 2, -.9))) / h).astype(int); k = ((i >= 0) & (i < n)).all(1); i = i[k]; C = np.bincount(np.ravel_multi_index(i.T, n), np.clip(l[k, 0] / 1.5, .1, 1), n.prod()).reshape(n).astype(np.float32); C = gaussian_filter(C, 1.1, mode=('nearest', 'wrap', 'nearest'))
    return lambda v: map_coordinates(C, ((v - np.array((XO, -shore.WY / 2, -.9))) / h - .5).T, order=1, mode='nearest')
def surface(q, oc, tiles=(-2, -1, 0, 1, 2)):
    """Copies of the simulated strip, welded where they meet, with the open sea's chop fading in offshore."""
    v, f = q['v'].astype(np.float64), q['f'].astype(np.int64); b = shore.bed(v[:, 0], v[:, 1]); deep = v[:, 2] - b; f = f[(deep[f] > -.03).any(1) & (v[f, 0] > XO - .016).all(1)]; u = np.unique(f); m = np.full(len(v), -1); m[u] = np.arange(len(u)); v, f = v[u], m[f]
    nc, lb = connected_components(coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), False); f = f[np.bincount(lb)[lb[f[:, 0]]] > 1500]; u = np.unique(f); m = np.full(len(v), -1); m[u] = np.arange(len(u)); v, f = v[u], m[f]   # crumbs of water are drawn as drops instead
    # the front of the swash always carries foam
    v[:, 0] = np.maximum(v[:, 0], XO); ff = foam_field(q); fo = ff(v); fo = 1 - np.exp(-fo / max(float(np.percentile(fo[fo > .02], 72)), 1e-3) * 1.15); e = edge(top(q)); s = np.interp(np.mod(v[:, 1] + shore.WY / 2, shore.WY), np.arange(len(e)) * .02, e) - v[:, 0]; fo = np.maximum(fo, .96 * (1 - ramp(s, .05, .30))); W = shore.WY; n = len(v); V = np.concatenate([v + np.array((0, t * W, 0)) for t in tiles]); F = np.concatenate([f + k * n for k in range(len(tiles))]); Fo = np.tile(fo, len(tiles)).astype(np.float32)
    lo, hi = np.where(np.abs(v[:, 1] + W / 2) < 1e-4)[0], np.where(np.abs(v[:, 1] - W / 2) < 1e-4)[0]; key = lambda i: np.round(v[i][:, [0, 2]] / 2e-4).astype(np.int64) @ np.array((1 << 24, 1)); kl, kh = key(lo), key(hi); o = np.argsort(kl); j = np.clip(np.searchsorted(kl[o], kh), 0, len(o) - 1); ok = kl[o][j] == kh; same = np.arange(len(V)); print('[sea] seam', len(lo), len(hi), 'matched', ok.sum(), flush=True)
    for k in range(len(tiles) - 1): same[hi[ok] + k * n] = lo[o][j[ok]] + (k + 1) * n
    F = same[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; V = smooth(V, F, V[:, 0] > XO + .05); N = nrm(V, F); x, y = V[:, 0], V[:, 1]; d = np.tile(v[:, 2] - shore.bed(v[:, 0], v[:, 1]), len(tiles)); shal = ramp(d, .02, .20); off = 1 - ramp(x, XO, -6.); up = np.clip(N[:, 2] * np.sign(np.median(N[:, 2])), 0, 1); N = N * np.sign(np.median(N[:, 2]))
    a, r = oc.at(x, y, 0), oc.at(x, y, 1); wa, wr = (.10 + .90 * off) * shal * up, (.55 + .45 * off) * shal * (.25 + .75 * up)
    zf = V[:, 2] * (1 - off ** 3 * ramp(-x, -XO - 1.2, -XO)); V[:, 2] = zf + a[0] * wa + r[0] * wr * up; V[:, 0] += (a[1] * wa + r[1] * wr) * ramp(x, XO, XO + .5) + N[:, 0] * r[0] * wr * (1 - up) * .8; V[:, 1] += a[2] * wa + r[2] * wr
    u = np.unique(F); m = np.full(len(V), -1); m[u] = np.arange(len(u)); V, F, Fo = V[u].astype(np.float32), m[F].astype(np.int32), Fo[u]; N = nrm(V, F)
    if np.median(N[:, 2]) < 0: F = F[:, ::-1]; N = -N
    return V, F, N, Fo
def axis(lo, hi, h, far, g=1.03):
    c = list(np.arange(lo, hi, h)); s = h
    while c[-1] < far[1]: s *= g; c.append(c[-1] + s)
    s = h
    while c[0] > far[0]: s *= g; c.insert(0, c[0] - s)
    return np.array(c)
def open_sea(oc):
    x = [XO]; s = .03
    while x[-1] > -900: s = min(s * 1.018, 40); x.append(x[-1] - s)
    y = axis(-21, 21, .06, (-900, 900), 1.05); X, Y = np.meshgrid(np.array(x), y, indexing='ij'); a, r = oc.at(X, Y, 0), oc.at(X, Y, 1); e = ramp(-X, -XO, -XO + .5); dist = np.hypot(X, Y); k = 1 - .55 * ramp(dist, 60, 400); kr = 1 - ramp(dist, 25, 90); sw = .05 * np.sin((X * .97 + Y * .10) * 2 * math.pi / 9.5 + 1.2 * np.sin(Y * .05)) * ramp(-X, 14, 40)
    P = np.dstack([X + (a[1] * k + r[1] * kr) * e, Y + a[2] * k * e + r[2] * kr * e, a[0] * k + r[0] * kr + sw]); return P
def spray(q, n_max=3000000, seed=1):
    """white-water particles to draw as points: flying drops, and froth thick enough to stand up"""
    p, l, ph = q['wp'], q['wl'].astype(np.float32), q['wphi'].astype(np.float32); r = np.random.default_rng(seed); b = shore.bed(p[:, 0], p[:, 1]); ok = (ph > -.35) & (p[:, 2] > b + .002) & (p[:, 0] > XO + 1); p, l, ph = p[ok], l[ok], ph[ok]
    if len(p) > n_max: i = r.choice(len(p), n_max, False); p, l, ph = p[i], l[i], ph[i]
    u = r.random(len(p)); fly = ph > .75; rad = np.where(fly, .0005 + .0022 * u ** 6, .0004 + .0008 * u ** 5); p = p + r.normal(size=p.shape) * .004; return p.astype(np.float32), rad.astype(np.float32), fly
def caustics(V, F, sun, h=.008):
    """Send sunlight down through the water surface (Snell, Fresnel) and collect it on the sand. 1 = as bright as the same sand with flat, clear air above."""
    k = (np.abs(V[F[:, 0], 1]) < shore.WY / 2 + .6) & (V[F[:, 0], 0] > -9.5); T = V[F[k]].astype(np.float64); c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(c, axis=1) / 2; ok = A > 1e-10; T, c, A = T[ok], c[ok], A[ok]; n = c / (2 * A)[:, None]; n *= np.sign(n[:, 2:3] + 1e-12); L = -np.asarray(sun, float); ci = -(n @ L); ok = ci > .02; T, n, A, ci = T[ok], n[ok], A[ok], ci[ok]
    eta = 1 / 1.333; ct = np.sqrt(1 - eta ** 2 * (1 - ci ** 2)); D = eta * L + (eta * ci - ct)[:, None] * n; Fr = .5 * (((ci - 1.333 * ct) / (ci + 1.333 * ct)) ** 2 + ((1.333 * ci - ct) / (1.333 * ci + ct)) ** 2); x0, x1 = -9.6, 3.2; nx, ny = int((x1 - x0) / h), round(shore.WY / h); E = np.zeros(nx * ny); rs = np.random.default_rng(2); S = 10
    for _ in range(S):
        a, b = np.sqrt(rs.random(len(T))), rs.random(len(T)); P = T[:, 0] * (1 - a)[:, None] + T[:, 1] * (a * (1 - b))[:, None] + T[:, 2] * (a * b)[:, None]; t = np.zeros(len(P))
        for _ in range(6): X = P + D * t[:, None]; t = np.maximum(0, t + (X[:, 2] - shore.bed(X[:, 0], X[:, 1])) / np.maximum(-D[:, 2], .05))
        X = P + D * t[:, None]; i = ((X[:, 0] - x0) / h).astype(int); j = ((X[:, 1] + shore.WY / 2) / h).astype(int); g = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); E += np.bincount(i[g] * ny + j[g], (A * ci * (1 - Fr))[g] / S, nx * ny)
    E = gaussian_filter(E.reshape(nx, ny) / (h * h * max(sun[2], .05)), .9, mode=('nearest', 'wrap'))
    def at(x, y): return map_coordinates(E, [np.ravel((x - x0) / h - .5), np.ravel(np.mod(y + shore.WY / 2, shore.WY) / h - .5)], order=1, mode='grid-wrap').reshape(np.shape(x))
    return at
def top(q, h=.02):
    """height of the highest water over (x, y), and how far up the beach it has been"""
    v = q['v']; nx, ny = int((4 - XO) / h), round(shore.WY / h); Z = np.full(nx * ny, -9.); i = ((v[:, 0] - XO) / h).astype(int); j = ((v[:, 1] + shore.WY / 2) / h).astype(int).clip(0, ny - 1); k = (i >= 0) & (i < nx) & (v[:, 2] > shore.bed(v[:, 0], v[:, 1]) + .004); np.maximum.at(Z, i[k] * ny + j[k], v[k, 2]); return Z.reshape(nx, ny)
def edge(Z, h=.02):   # the last column of connected water, per y
    w = Z > -8; e = np.array([XO + h * (np.where(w[:, j])[0].max() if w[:, j].any() else 0) for j in range(Z.shape[1])]); return gaussian_filter1d(e, 3, mode='wrap')
