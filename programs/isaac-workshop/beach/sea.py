"""The open sea, and what the simulated water needs to be rendered: one welded surface, foam, spray, wet sand and caustics."""
import math, numpy as np, shore
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.ndimage import map_coordinates, gaussian_filter, gaussian_filter1d
G = 9.81; XO = -10.2; AB = np.array((2.2, .36, .17))     # where the simulation hands over to the open sea; absorption per metre
class Ocean:
    """Tessendorf's FFT ocean with a JONSWAP spectrum and choppy crests. One periodic patch, split into chop and ripples."""
    def __init__(s, N=2048, L=40., wind=3.6, fetch=900., depth=.8, toward=math.radians(12), t=40., seed=3, chop=.85):
        r = np.random.default_rng(seed); k1 = np.fft.fftfreq(N, L / N) * 2 * math.pi; KX, KY = np.meshgrid(k1, k1, indexing='ij'); K = np.hypot(KX, KY); K[0, 0] = 1e-6; w = np.sqrt(G * K * np.tanh(K * depth)); wp = 22 * (G * G / (wind * fetch)) ** (1 / 3); al = .076 * (wind ** 2 / (fetch * G)) ** .22
        sg = np.where(w <= wp, .07, .09); S = al * G * G / w ** 5 * np.exp(-1.25 * (wp / w) ** 4) * 3.3 ** np.exp(-((w - wp) ** 2) / (2 * sg ** 2 * wp ** 2)); dwdk = G * (np.tanh(K * depth) + K * depth / np.cosh(np.minimum(K * depth, 50)) ** 2) / (2 * w); th = np.arctan2(KY, KX) - toward; D = np.where(np.cos(th) > 0, 2 / math.pi * np.cos(th) ** 2, 0) + .02
        A = np.sqrt(2 * S * D * dwdk / K) * (2 * math.pi / L) * np.exp(-(K / 170) ** 2); A[0, 0] = 0; h0 = (r.normal(size=(N, N)) + 1j * r.normal(size=(N, N))) / math.sqrt(2) * A / math.sqrt(2); hc = np.conj(np.roll(h0[::-1, ::-1], 1, (0, 1))); s.wave = h0, hc, w; s.K, s.KX, s.KY, s.chop = K, KX, KY, chop
        s.L, s.N = L, N; s.set_time(t); print('[sea] significant height: chop %.3f, ripples %.3f, fine %.4f m' % tuple(4 * m[0].std() for m in s.maps), flush=True)
    def set_time(s, t):
        h0, hc, w = s.wave; K, KX, KY, chop, N = s.K, s.KX, s.KY, s.chop, s.N; H = h0 * np.exp(-1j * w * t) + hc * np.exp(1j * w * t); lo = np.exp(-(K / 11.) ** 2); fine = 1 - np.exp(-(K / 26.) ** 2); f = lambda q: np.real(np.fft.ifft2(q)) * N * N; s.maps = [[f(H * q), f(-1j * KX / K * H * q) * chop, f(-1j * KY / K * H * q) * chop] for q in (lo, (1 - lo) * (1 - fine), (1 - lo) * fine)]; from scipy.ndimage import spline_filter; s.maps = [m if k == 0 else [spline_filter(x, 3, np.float32, 'grid-wrap') for x in m] for k, m in enumerate(s.maps)];   # cubic: the 2 cm grid of the patch must not show in the ripples
    def at(s, x, y, k): c = np.stack([np.ravel(x), np.ravel(y)]) / s.L * s.N; return [map_coordinates(m, c, order=1 if k == 0 else 3, mode='grid-wrap', prefilter=False).reshape(np.shape(x)).astype(np.float32) for m in s.maps[k]]
def ramp(x, a, b): t = np.clip((np.asarray(x) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def nrm(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n = np.stack([sum(np.bincount(f[:, i], c[:, k], len(v)) for i in range(3)) for k in range(3)], 1); return (n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)).astype(np.float32)
def smooth(V, F, free, n=8):
    """Taubin smoothing: takes the steps of the simulation grid out of the surface without shrinking it"""
    i, j = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]; A = coo_matrix((np.ones(2 * len(i), np.float32), (np.r_[i, j], np.r_[j, i])), (len(V),) * 2).tocsr(); d = np.maximum(np.asarray(A.sum(1)), 1); V = V.copy()
    for _ in range(n):
        for k in (.55, -.58): V += k * (A @ V / d - V) * free[:, None]
    return V
def load(path):
    q = dict(np.load(path))
    for k in ('v', 'wp'):
        if q[k].dtype == np.int16: q[k] = (q[k] * np.float32(4e-4) + np.array((-4., 0., 0.), np.float32)).astype(np.float32)
    return q
WY = shore.WY; REFS = {}   # how dense the foam of the last frame was. A film uses the same numbers for every frame
def foam_field(q, h=.018):   # share of the surface under foam, from the white-water particles that are at the surface
    p, l, ph = q['wp'], q['wl'][:, 0].astype(np.float32), q['wphi'].astype(np.float32); ok = (ph < .9) & (ph > -1.6); p, l = p[ok], l[ok]; n = np.array([(4 - XO) / h, WY / h, 1.9 / h]).astype(int); o = np.array((XO, -WY / 2, -.9)); i = ((p - o) / h).astype(int); k = ((i >= 0) & (i < n)).all(1); i = i[k]; C = np.bincount(np.ravel_multi_index(i.T, n), np.clip(l[k] / 1.5, .1, 1), n.prod()).reshape(n).astype(np.float32); C = gaussian_filter(C, 1.2, mode=('nearest', 'wrap', 'nearest'))
    return lambda v: map_coordinates(C, ((v - o) / h - .5).T, order=1, mode='nearest')
class Flow:
    """Where each bit of surface water was a moment ago: steps back through the saved frames. Foam is drawn in those old coordinates, so it is stretched and torn the way the water moved."""
    def __init__(s, Q, h=.05):
        s.h, s.n = h, (int((4 - XO) / h), round(WY / h)); s.g = []
        for q in Q:
            v, u = q['v'], q['vel'].astype(np.float32); i = ((v[:, 0] - XO) / h).astype(int); j = ((v[:, 1] + WY / 2) / h).astype(int) % s.n[1]; k = (i >= 0) & (i < s.n[0]) & (v[:, 2] > shore.bed(v[:, 0], v[:, 1]) + .003); i, j, u, z = i[k], j[k], u[k], v[k, 2]; c = i * s.n[1] + j; w = np.exp(np.clip(z * 18, -20, 20)); W = np.bincount(c, w, np.prod(s.n)).reshape(s.n); sm = lambda a: gaussian_filter(a, 1.1, mode=('nearest', 'wrap')); d = sm(W) + 1e-9; s.g.append([sm(np.bincount(c, w * u[:, m], np.prod(s.n)).reshape(s.n)) / d for m in (0, 1)])
        s.t = [float(q['t']) for q in Q]
    def back(s, x, y, T=.45, n=9):   # Q runs from the frame itself backwards
        x0, y0 = np.array(x, np.float64), np.array(y, np.float64); X, Y = x0.copy(), y0.copy(); dt = T / n
        for k in range(n):
            t = s.t[0] - (k + .5) * dt; a = min(max(np.searchsorted(-np.array(s.t), -t) - 1, 0), len(s.t) - 2); f = np.clip((s.t[a] - t) / (s.t[a] - s.t[a + 1]), 0, 1); c = [(X - XO) / s.h - .5, np.mod(Y + WY / 2, WY) / s.h - .5]
            U = [sum(w * map_coordinates(s.g[b][m], c, order=1, mode='grid-wrap') for b, w in ((a, 1 - f), (a + 1, f))) for m in (0, 1)]; X -= U[0] * dt; Y -= U[1] * dt
        return X, Y
_w = np.random.default_rng(17); _W = [(2 * math.pi / l * np.array((math.cos(t), math.sin(t))), p, s * l / 2 / math.pi) for l, t, p, s in zip(np.exp(_w.uniform(math.log(.016), math.log(.085), 34)), _w.uniform(0, 2 * math.pi, 34), _w.uniform(0, 2 * math.pi, 34), _w.uniform(.0015, .0042, 34))]
def still(x, y):   # tiny waves that run every way over thin, quiet water; wavelengths 2 to 8 cm, slope about 0.01
    return sum(a * np.sin(k[0] * x + k[1] * y + p) for k, p, a in _W)
class Swash:
    """The thin sheet that runs up the sand. The solver's 2 cm cells are too coarse for it, so its last stretch is a height field with a smooth, rounded front."""
    def __init__(s, q, back=.42, h=.02, seed=6):
        from scipy.ndimage import median_filter
        s.h, s.back = h, back; Z = top(q, h); raw = np.array([XO + h * (np.where(Z[:, j] > -8)[0].max() if (Z[:, j] > -8).any() else 0) for j in range(Z.shape[1])]); e = gaussian_filter1d(median_filter(raw, 31, mode='wrap'), 9, mode='wrap'); r = np.random.default_rng(seed); n = len(e); f = np.fft.rfftfreq(n, h); a = np.fft.irfft(np.fft.rfft(r.normal(size=n)) * np.exp(-(f / 1.6) ** 2) * (f > .12) * (f + .2) ** -1.1, n); a /= a.std(); s.e = e + .035 * np.abs(a) - .02 + .006 * gaussian_filter1d(r.normal(size=n), 2, mode='wrap') * 2; s.y = -WY / 2 + (np.arange(n) + .5) * h
        x = XO + (np.arange(Z.shape[0]) + .5) * h; b = shore.bed(x[:, None], s.y[None]); w = (Z > -8).astype(np.float32); g = lambda v: gaussian_filter(v, 3.5, mode=('nearest', 'wrap')); s.D = g(np.where(w > 0, Z - b, 0)) / np.maximum(g(w), .08)
    def edge(s, y): return np.interp(np.mod(np.asarray(y) + WY / 2, WY), np.r_[s.y - s.y[0] + s.h / 2, WY + s.h / 2], np.r_[s.e, s.e[:1]])
    def depth(s, x, y): return map_coordinates(s.D, [(x - XO) / s.h - .5, np.mod(y + WY / 2, WY) / s.h - .5], order=1, mode='grid-wrap')
    def height(s, x, y):   # water level over the sheet; the front is as round as a real one, about 3 mm high
        d = np.clip(s.depth(x, y), .0030, .06); t = np.maximum(s.edge(y) - x, 0); return shore.bed(x, y) + np.minimum(d, np.sqrt(t * .0011) + t * .04) * ramp(t, -.001, .004) + still(x, y) * ramp(t, .004, .06)
    def sheet(s, y0, y1, hy=.0032, nx=190):
        y = np.arange(y0, y1 + hy / 2, hy); t = np.linspace(0, 1, nx) ** 1.8; Y, T = np.meshgrid(y, t, indexing='ij'); X = s.edge(Y) - (s.back + .01) * T; return np.dstack([X, Y, s.height(X, Y) - .0006 * (T < 1e-6)])
def surface(q, oc, sw, fl, tiles=(-1, 0, 1), ref=None, ymax=None):
    """The simulated strip and its copies, welded where they meet, with the open sea's chop fading in offshore."""
    v, f = q['v'].astype(np.float64), q['f'].astype(np.int64); b = shore.bed(v[:, 0], v[:, 1]); deep = v[:, 2] - b; cut = sw.edge(v[:, 1]) - sw.back; f = f[(deep[f] > -.03).any(1) & (v[f, 0] > XO - .016).all(1) & (v[f, 0] < cut[f]).any(1)]; u = np.unique(f); m = np.full(len(v), -1); m[u] = np.arange(len(u)); v, f = v[u], m[f]
    nc, lb = connected_components(coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v),) * 2), False); f = f[np.bincount(lb)[lb[f[:, 0]]] > 1500]; u = np.unique(f); m = np.full(len(v), -1); m[u] = np.arange(len(u)); v, f = v[u], m[f]   # crumbs of water are drawn as drops instead
    v[:, 0] = np.maximum(v[:, 0], XO); ff = foam_field(q); fo = ff(v); ref = ref or max(float(np.percentile(fo[fo > .02], 62)), 1e-3); REFS['foam'] = ref; fo = fo / ref; broke = ramp(v[:, 0], -1.15, -.75) * (1 - ramp(v[:, 0], .1, .6)) * ramp(v[:, 2], .08, .20) * ramp(fo, .01, .12); fo = 1 - np.exp(-fo * 1.15 - 1.6 * broke); W = WY; n = len(v); V = np.concatenate([v + np.array((0, t * W, 0)) for t in tiles]); F = np.concatenate([f + k * n for k in range(len(tiles))]); Fo = np.tile(fo, len(tiles)).astype(np.float32)
    lo, hi = np.where(np.abs(v[:, 1] + W / 2) < 1e-4)[0], np.where(np.abs(v[:, 1] - W / 2) < 1e-4)[0]; key = lambda i: np.round(v[i][:, [0, 2]] / 2e-4).astype(np.int64) @ np.array((1 << 24, 1)); kl, kh = key(lo), key(hi); o = np.argsort(kl); j = np.clip(np.searchsorted(kl[o], kh), 0, len(o) - 1); ok = kl[o][j] == kh; same = np.arange(len(V)); print('[sea] seam', len(lo), len(hi), 'matched', ok.sum(), flush=True)
    for k in range(len(tiles) - 1): same[hi[ok] + k * n] = lo[o][j[ok]] + (k + 1) * n
    F = same[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if ymax: F = F[(np.abs(V[F, 1]) < ymax).all(1)]; u = np.unique(F); m = np.full(len(V), -1); m[u] = np.arange(len(u)); V, F, Fo = V[u], m[F], Fo[u]
    free = V[:, 0] > XO + .05; V = smooth(V, F, free, 8); V = smooth(V, F, free * (1 - ramp(Fo, .10, .45)), 34)   # unbroken water is made very smooth, its ripples are added below
    N = nrm(V, F); x, y = V[:, 0], V[:, 1]; d = V[:, 2] - shore.bed(V[:, 0], V[:, 1]); shal = ramp(d, .02, .20); off = 1 - ramp(x, XO, -6.); N = N * np.sign(np.median(N[:, 2])); up = np.clip(N[:, 2], 0, 1)
    a, r = oc.at(x, y, 0), oc.at(x, y, 1); g = oc.at((x + .8 * V[:, 2]) * .45, y, 2); wa = (.05 + .95 * off) * shal * up; wr = (.16 + .84 * off) * shal * up; wg = (.55 + .45 * off) * shal * (1 - .7 * Fo)
    zf = V[:, 2] * (1 - off ** 3 * ramp(-x, -XO - 1.2, -XO)); V[:, 2] = zf; tip = ramp(x, XO, XO + .5); V[:, 2] += a[0] * wa + r[0] * wr; V[:, 0] += (a[1] * wa + r[1] * wr) * tip; V[:, 1] += a[2] * wa + r[2] * wr; V += N * (g[0] * wg * (tip * .9 + .1))[:, None]
    nearcut = ramp(V[:, 0], sw.edge(V[:, 1]) - sw.back - .25, sw.edge(V[:, 1]) - sw.back); V[:, 2] = V[:, 2] * (1 - nearcut) + np.where(nearcut > 0, sw.height(V[:, 0], V[:, 1]), 0) * nearcut
    u = np.unique(F); m = np.full(len(V), -1); m[u] = np.arange(len(u)); V, F, Fo = V[u].astype(np.float32), m[F].astype(np.int32), Fo[u]; N = nrm(V, F)
    if np.median(N[:, 2]) < 0: F = F[:, ::-1]; N = -N
    return V, F, N, Fo, lambda p: 1 - np.exp(-ff(np.c_[p[:, 0], np.mod(p[:, 1] + W / 2, W) - W / 2, p[:, 2]]) / ref * 1.15)
def axis(lo, hi, h, far, g=1.03):
    c = list(np.arange(lo, hi, h)); s = h
    while c[-1] < far[1]: s *= g; c.append(c[-1] + s)
    s = h
    while c[0] > far[0]: s *= g; c.insert(0, c[0] - s)
    return np.array(c)
def open_sea(oc, big):
    """The sea beyond the simulated strip: wind chop, and groups of longer waves coming in from a second, wider ocean patch that is turned a little so the two never repeat together"""
    x = [XO]; s = .03
    while x[-1] > -1500: s = min(s * 1.016, 60); x.append(x[-1] - s)
    y = axis(-24, 24, .06, (-1500, 1500), 1.045); X, Y = np.meshgrid(np.array(x), y, indexing='ij'); a, r, g = oc.at(X, Y, 0), oc.at(X, Y, 1), oc.at(X, Y, 2); e = ramp(-X, -XO, -XO + .5); dist = np.hypot(X, Y); k = 1 - .45 * ramp(dist, 60, 500); kr = 1 - ramp(dist, 25, 110); c, s_ = math.cos(.21), math.sin(.21); b = big.at(X * c - Y * s_, X * s_ + Y * c, 0); b2 = big.at(X * c - Y * s_, X * s_ + Y * c, 1); eb = ramp(-X, -XO + .2, 26.) * (.18 + 1.25 * np.maximum(0, np.sin(X * .045 + Y * .021 + 1.)) ** 2) * (1 - .35 * ramp(dist, 300, 1200)); k2 = 1 - ramp(dist, 150, 600)   # v5: swells come in sets, with flat spells between
    return np.dstack([X + (a[1] * k + r[1] * kr) * e + (b[1] + b2[1] * k2) * eb, Y + a[2] * k * e + r[2] * kr * e, a[0] * k + r[0] * kr + g[0] * kr * e + (b[0] + b2[0] * k2) * eb])
def spray(q, rng, reps=5, n_max=9000000):
    """Flying water as short streaks, drawn out along each drop's own velocity, and the finest part as a haze of tiny drops. Returns start, end, radius of the streaks; position, radius of the haze."""
    p, l, ph, u = q['wp'], q['wl'][:, 0].astype(np.float32), q['wphi'].astype(np.float32), q['wv'].astype(np.float32); b = shore.bed(p[:, 0], p[:, 1]); k = (ph > .75) & (p[:, 2] > b + .004 + .07 * ramp(p[:, 0], .2, .9)) & (p[:, 0] > XO + 1); p, u = p[k], u[k]; m = len(p); out = []
    for c in range(reps): d = rng.normal(size=(m, 3)).astype(np.float32); t = rng.normal(size=(m, 1)).astype(np.float32); out.append((p + d * (.004 + .004 * c) + u * t * .010, u * (1 + .12 * d)))
    P = np.concatenate([o[0] for o in out]); U = np.concatenate([o[1] for o in out]); P = feather(P)[0]; keep = rng.permutation(len(P))[:n_max]; P, U = P[keep], U[keep]; R = .00016 + .00040 * rng.random(len(P)) ** 3 + .0011 * rng.random(len(P)) ** 28; T = rng.uniform(.0012, .0032, len(P))[:, None]; T = np.minimum(T, .0065 / np.maximum(np.linalg.norm(U, axis=1), 1e-3)[:, None]); return (P - U * T / 2).astype(np.float32), (P + U * T / 2).astype(np.float32), R.astype(np.float32), p, u
WIND = np.array((-2.2, -.3, .35), np.float32)   # v5: a light offshore wind, m/s, that the spray drifts in (it is what holds a plunging lip up)
def feather(P, U=None):
    """spray and mist above the crest drift back in the wind: the higher above the water a drop is, the longer it has been flying and the further it has drifted"""
    lift = np.clip(P[:, 2] - .10, 0, .6).astype(np.float32); return P + WIND[None] * (lift * .22)[:, None], U
def whip(q, sw, x0=-7., x1=3.2, h=.0105, seed=4, refs=None, ymax=None, lev=0.):
    """The body of the white water. Foam and bubble particles are gathered on a fine grid, the grid is eaten into billows, and its outside becomes a mesh. Returns pieces of (vertices, triangles)."""
    import warp as wp
    wp.init(); wp.config.quiet = True; p, l, ph = q['wp'], q['wl'][:, 0].astype(np.float32), q['wphi'].astype(np.float32); bz = shore.bed(p[:, 0], p[:, 1]); k = (ph > -.9) & (ph < 3.5) & (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 2] > bz + .004); p, w = p[k], np.clip(l[k] / 1.2, .15, 1); z0 = -.35; nz, nx = int(1.45 / h), int((x1 - x0) / h); r = np.random.default_rng(seed); n = 192; f = np.fft.fftfreq(n) * n; K = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2); G_ = lambda c: (lambda a: a / a.std())(np.real(np.fft.ifftn(np.fft.fftn(r.normal(size=(n, n, n))) * np.exp(-(np.log(np.maximum(K, .3) / c) / .5) ** 2)))); bil = (1 - np.abs(G_(9.))) * .55 + (1 - np.abs(G_(22.))) * .30 + (1 - np.abs(G_(48.))) * .15; out = []; ny = 400; pad = 6; tot = round(WY / h); ref, refw = refs or (None, None); own = q['wn'][k].astype(np.float32) / 255 * 2.4 - 1.2 if 'wn' in q else None
    for j0 in range(0, tot, ny):
        y0 = -WY / 2 + j0 * h; m = min(ny, tot - j0); yy = np.mod(p[:, 1] - y0 + pad * h, WY) / h; k = yy < m + 2 * pad + 1
        if k.sum() < 2000 or (ymax and (y0 > ymax or y0 + m * h < -ymax)): continue
        s = (nx, m + 2 * pad + 1, nz); i = np.stack([(p[k, 0] - x0) / h, yy[k], (p[k, 2] - z0) / h], 1).astype(int); ok = ((i >= 0) & (i < s)).all(1); i = i[ok]; C = np.bincount(np.ravel_multi_index(i.T, s), w[k][ok], np.prod(s)).reshape(s).astype(np.float32); Cw = gaussian_filter(C, 4.5); C = gaussian_filter(C, 1.5)
        if ref is None: ref = float(np.percentile(C[C > .05], 88)); refw = float(np.percentile(Cw[Cw > .05], 88)); REFS['whip'] = ref, refw; print('[sea] whip density', ref, refw, flush=True)
        C /= ref; I = [np.arange(s[0]) % n, (np.arange(s[1]) + j0 - pad) % n, np.arange(s[2]) % n]; B = bil[np.ix_(*I)].astype(np.float32) if own is None else (lambda a, b: gaussian_filter(a, 1.3) / (gaussian_filter(b, 1.3) + .02) * 1.5)(*[np.bincount(np.ravel_multi_index(i.T, s), z, np.prod(s)).reshape(s).astype(np.float32) for z in (w[k][ok] * own[k][ok], w[k][ok])]); X_ = (x0 + (np.arange(nx) + .5) * h)[:, None, None]; C = np.log(C + .02) + .95 * (B - .35) + .70 - .75 * ramp(X_, -.6, .9) - 1.1 * ramp(X_, .5, 1.3) - 3. * (1 - ramp(sw.edge(y0 + (np.arange(s[1]) - pad) * h)[None, :, None] - X_, .12, .60)) * ramp(X_, .3, .9); C[0] = C[-1] = -3; C[:, :, 0] = C[:, :, -1] = -3
        mc = wp.MarchingCubes(*s, device='cuda:0'); mc.surface(wp.array(-C, dtype=float, device='cuda:0'), -float(lev)); V = mc.verts.numpy().astype(np.float64); F = mc.indices.numpy().reshape(-1, 3)   # v5: lev > 0 gives the dense core inside the white water
        if not len(F): continue
        c = V[F].mean(1)[:, 1]; F = F[(c >= pad) & (c < pad + m)]; u = np.unique(F); mm = np.full(len(V), -1); mm[u] = np.arange(len(u)); V, F = V[u], mm[F]
        nc, lb = connected_components(coo_matrix((np.ones(2 * len(F)), (np.r_[F[:, 0], F[:, 1]], np.r_[F[:, 1], F[:, 2]])), (len(V),) * 2), False); F = F[np.bincount(lb)[lb[F[:, 0]]] > 60]
        if not len(F): continue
        V = smooth(V, F, np.ones(len(V)), 2); dens = np.clip(map_coordinates(Cw, (V - .5).T, order=1, mode='nearest') / refw, 0, 1.2) ** .6; V = np.c_[x0 + V[:, 0] * h, y0 + (V[:, 1] - pad) * h, z0 + V[:, 2] * h]; lv = shore.bed(V[:, 0], V[:, 1]) + sw.depth(V[:, 0], V[:, 1]); t = np.maximum(sw.edge(V[:, 1]) - V[:, 0], 0); k = 1 - ramp(V[:, 0], -.4, 1.0) * (1 - .12 - .22 * ramp(t, .15, 1.2)); hi = V[:, 2] - lv; V[:, 2] = lv + np.where(hi > 0, hi * k, hi); out.append((V, F, dens.astype(np.float32)))   # foam that has run up the sand lies low
    return out
def froth_dots(V, F, share, n, rng, lift, eye, seat=.4):
    """n candidate bubbles on a surface, more of them close to a camera, kept where share(points, triangle, weights) says so. Returns positions and radii."""
    T = V[F]; c = T.mean(1); A = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; d = np.min([np.linalg.norm(c - np.array(e), axis=1) for e in eye], 0).clip(.5, 30); rad = .00042 * np.maximum(d, .75) ** .9; w = A / rad ** 2; i = np.searchsorted(np.cumsum(w) / w.sum(), rng.random(n)).clip(0, len(F) - 1); a, b = np.sqrt(rng.random(n)), rng.random(n); W = np.stack([1 - a, a * (1 - b), a * b], 1); P = (T[i] * W[..., None]).sum(1); s = share(P, i, W); k = rng.random(n) < s; N = np.cross(T[i[k], 1] - T[i[k], 0], T[i[k], 2] - T[i[k], 0]); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; R = rad[i[k]] * (.45 + 1.1 * rng.random(k.sum()) ** 3); return (P[k] + N * (lift * rng.random(k.sum()) ** 2 * s[k] + R * seat)[:, None]).astype(np.float32), R.astype(np.float32)
def caustics(V, F, sun, h=.008):
    """Send sunlight down through the water surface (Snell, Fresnel) and collect it on the sand. 1 = as bright as the same sand with flat, clear air above."""
    k = (np.abs(V[F[:, 0], 1]) < shore.WY / 2 + .6) & (V[F[:, 0], 0] > -9.5); T = V[F[k]].astype(np.float64); c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); A = np.linalg.norm(c, axis=1) / 2; ok = A > 1e-10; T, c, A = T[ok], c[ok], A[ok]; n = c / (2 * A)[:, None]; n *= np.sign(n[:, 2:3] + 1e-12); L = -np.asarray(sun, float); ci = -(n @ L); ok = ci > .02; T, n, A, ci = T[ok], n[ok], A[ok], ci[ok]
    eta = 1 / 1.333; ct = np.sqrt(1 - eta ** 2 * (1 - ci ** 2)); D = eta * L + (eta * ci - ct)[:, None] * n; Fr = .5 * (((ci - 1.333 * ct) / (ci + 1.333 * ct)) ** 2 + ((1.333 * ci - ct) / (1.333 * ci + ct)) ** 2); x0, x1 = -9.6, 3.6; nx, ny = int((x1 - x0) / h), round(shore.WY / h); E = np.zeros(nx * ny); rs = np.random.default_rng(2); S = 10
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
