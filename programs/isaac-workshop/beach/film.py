"""The beach in motion: eight and a half seconds of film, three and a half times slower than real.

python film.py pre                 reads every saved frame of the simulation once: water levels, currents, the edge on the sand, which drop is which
python film.py static              what never changes shape: sand, moat, the ducks in the water at rest  -> film/static.usdc
python film.py water n=5           the sea, foam, spray and wet sand of each film frame (5 at a time)  -> film/wat_####.usdc
Needs sim/film (wave.py ... film=1), set.usdc, joints.json and the still's water.usdc. motion.py moves the ducks, filmrender.py makes the pictures.

Film frame k is simulation frame S0 + k. Everything that looks random (bubbles, spray, foam lace) is tied to one drop or to the
moving water, never drawn anew, so nothing flickers."""
import sys, os, json, math, time
import numpy as np
import shore, sea
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, median_filter
a = dict(q.split('=', 1) if '=' in q else (q, 1) for q in sys.argv[1:]); ROOT = os.environ['BEACH_ROOT']; R = ROOT + os.sep; FD = R + 'film' + os.sep; os.makedirs(FD, exist_ok=True)
FPS = 87.5; S0 = 640; N = 215; SIM = a.get('sim', R + 'sim' + os.sep + 'film'); FIRST, LAST = 595, 962; CYC = 40   # frames of one turn of the foam's coordinates
T = lambda k: (S0 + k) / FPS   # time in the simulation
WY, XO = shore.WY, sea.XO; ramp = sea.ramp; fp = lambda s: os.path.join(SIM, 'f_%04d.npz' % s)
def hashed(n, seed): return np.random.default_rng(seed).random(n, dtype=np.float32)
# ---- once over the whole simulation
def bil():   # billows: the same noise as in sea.whip
    r = np.random.default_rng(4); n = 192; f = np.fft.fftfreq(n) * n; K = np.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2); G = lambda c: (lambda q: q / q.std())(np.real(np.fft.ifftn(np.fft.fftn(r.normal(size=(n, n, n))) * np.exp(-(np.log(np.maximum(K, .3) / c) / .5) ** 2)))); B = (1 - np.abs(G(9.))) * .55 + (1 - np.abs(G(22.))) * .30 + (1 - np.abs(G(48.))) * .15; return ((B - B.mean()) / B.std()).astype(np.float32)
def pre1(s):
    q = sea.load(fp(s)); fl = sea.Flow([q]); Z = sea.top(q); h = .02; w = Z > -8; raw = np.array([XO + h * (np.where(w[:, j])[0].max() if w[:, j].any() else 0) for j in range(Z.shape[1])])
    x = XO + (np.arange(Z.shape[0]) + .5) * h; y = -WY / 2 + (np.arange(Z.shape[1]) + .5) * h; b = shore.bed(x[:, None], y[None]); g = lambda v: gaussian_filter(v, 3.5, mode=('nearest', 'wrap')); D = g(np.where(w, Z - b, 0)) / np.maximum(g(w.astype(np.float32)), .08)
    np.savez(FD + 'pre_%04d.npz' % s, t=q['t'], g=np.array(fl.g[0], np.float16), Z=np.where(w, Z, np.nan).astype(np.float32), raw=median_filter(raw, 31, mode='wrap').astype(np.float32), D=D.astype(np.float16)); return s
def pre():
    from multiprocessing import Pool
    t0 = time.time(); todo = [s for s in range(FIRST, LAST + 1) if not os.path.exists(FD + 'pre_%04d.npz' % s)]
    with Pool(int(a.get('n', 6))) as P:
        for k, s in enumerate(P.imap_unordered(pre1, todo)):
            if k % 40 == 0: print('[f] pre', s, '%.0fs' % (time.time() - t0), flush=True)
    E = np.stack([np.load(FD + 'pre_%04d.npz' % s)['raw'] for s in range(FIRST, LAST + 1)]); np.save(FD + 'edge.npy', gaussian_filter(E, (2.5, 9), mode=('nearest', 'wrap')))
    B = bil(); n = 192; own = np.full(24000001, -1, np.float32); wn = np.zeros(24000001, np.uint8); cnt = []   # each drop keeps the billow noise of the place where it was born
    for s in range(FIRST, LAST + 1):
        with np.load(fp(s)) as q: wid, me, p = q['wid'], q['wl'][:, 1].astype(np.float32), q['wp'] * np.float32(4e-4)
        new = own[wid] != me; i = wid[new]; c = np.floor(p[new] / .0105).astype(int) % n; wn[i] = np.clip((B[c[:, 0], c[:, 1], c[:, 2]] + 1.2) / 2.4 * 255, 0, 255); own[i] = me[new]; np.save(FD + 'wn_%04d.npy' % s, wn[wid]); cnt.append((s, len(wid), int(new.sum())))
        if s % 40 == 0: print('[f] drops', cnt[-1], '%.0fs' % (time.time() - t0), flush=True)
    np.save(FD + 'cnt.npy', np.array(cnt)); print('[f] PRE OK', flush=True)
# ---- tools for one frame
def load(s): q = sea.load(fp(s)); q['wn'] = np.load(FD + 'wn_%04d.npy' % s); return q
EDGE = None
def edges():
    global EDGE
    if EDGE is None: EDGE = np.load(FD + 'edge.npy')
    return EDGE
def swash(s):   # sea.Swash, with an edge that has been smoothed in time
    w = sea.Swash.__new__(sea.Swash); w.h, w.back = .02, .42; e = edges()[s - FIRST].astype(float); r = np.random.default_rng(6); n = len(e); f = np.fft.rfftfreq(n, .02); q = np.fft.irfft(np.fft.rfft(r.normal(size=n)) * np.exp(-(f / 1.6) ** 2) * (f > .12) * (f + .2) ** -1.1, n); q /= q.std(); w.e = e + .035 * np.abs(q) - .02 + .012 * gaussian_filter1d(r.normal(size=n), 2, mode='wrap'); w.y = -WY / 2 + (np.arange(n) + .5) * .02; w.D = np.mean([np.load(FD + 'pre_%04d.npz' % j)['D'].astype(np.float32) for j in (max(s - 1, FIRST), s, min(s + 1, LAST))], 0); return w
class Back:
    """carries points back to where their water was at frame s1"""
    def __init__(s, lo, hi, step=5): s.f = np.arange(lo, hi + step, step).clip(None, LAST); s.g = {k: np.load(FD + 'pre_%04d.npz' % k)['g'].astype(np.float32) for k in s.f}
    def at(s, f):
        i = np.clip(np.searchsorted(s.f, f, 'right') - 1, 0, len(s.f) - 2); w = (f - s.f[i]) / max(s.f[i + 1] - s.f[i], 1); return s.g[s.f[i]] * (1 - w) + s.g[s.f[i + 1]] * w
    def __call__(s, x, y, s0, s1):
        X, Y = np.array(x, np.float32), np.array(y, np.float32); n = max(1, math.ceil((s0 - s1) / 5)); d = (s0 - s1) / n
        for k in range(n): g = s.at(s0 - (k + .5) * d); c = [(X - XO) / .05 - .5, np.mod(Y + WY / 2, WY) / .05 - .5]; U = [map_coordinates(g[m], c, order=1, mode='grid-wrap') for m in (0, 1)]; X -= U[0] * d / FPS; Y -= U[1] * d / FPS
        return X, Y
def turns(s):   # the two reset moments and the share of the second
    A = s - (s - FIRST) % CYC; B = s - (s - FIRST + CYC // 2) % CYC; q = (s - A) / CYC; return max(A, FIRST), max(B, FIRST), abs(2 * q - 1)
def caustics(V, F, sun, h=.012):   # sea.caustics for a film: always the same points of each triangle, so it does not sparkle by chance
    T3 = V[F].astype(np.float32); k = (np.abs(T3[:, 0, 1]) < 9) & (T3[:, 0, 0] > -4.5); T3 = T3[k]; c = np.cross(T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]); A = np.linalg.norm(c, axis=1) / 2; ok = A > 1e-9; T3, c, A = T3[ok], c[ok], A[ok]; n = c / (2 * A)[:, None]; n *= np.sign(n[:, 2:3] + 1e-12); L = -np.asarray(sun, np.float32); ci = -(n @ L); ok = ci > .02; T3, n, A, ci = T3[ok], n[ok], A[ok], ci[ok]; eta = 1 / 1.333; ct = np.sqrt(1 - eta ** 2 * (1 - ci ** 2)); D = eta * L + (eta * ci - ct)[:, None] * n; Fr = .5 * (((ci - 1.333 * ct) / (ci + 1.333 * ct)) ** 2 + ((1.333 * ci - ct) / (1.333 * ci + ct)) ** 2); x0, nx, ny = -5., int(9 / h), int(18 / h); E = np.zeros(nx * ny)
    bx = np.arange(-5.2, 4.2, .02); by = np.arange(-9.4, 9.4, .02); BG = shore.bed(bx[:, None], by[None]).astype(np.float32); bed = lambda x, y: map_coordinates(BG, [(x + 5.2) / .02, (y + 9.4) / .02], order=1, mode='nearest')
    for w in ((.6, .2, .2), (.2, .6, .2), (.2, .2, .6)):
        P = np.einsum('ijk,j->ik', T3, np.array(w, np.float32)); t = np.zeros(len(P), np.float32)
        for _ in range(4): t = np.maximum(0, t + (P[:, 2] + D[:, 2] * t - bed(P[:, 0] + D[:, 0] * t, P[:, 1] + D[:, 1] * t)) / np.maximum(-D[:, 2], .05))
        i = ((P[:, 0] + D[:, 0] * t - x0) / h).astype(int); j = ((P[:, 1] + D[:, 1] * t + 9) / h).astype(int); g = (i >= 0) & (i < nx) & (j >= 0) & (j < ny); E += np.bincount(i[g] * ny + j[g], (A * ci * (1 - Fr))[g] / 3, nx * ny)
    E = gaussian_filter(E.reshape(nx, ny) / (h * h * max(sun[2], .05)), 1.1); return lambda x, y: map_coordinates(E, [np.ravel((x - x0) / h - .5), np.ravel((y + 9) / h - .5)], order=1, mode='constant', cval=.95).reshape(np.shape(x))
# ---- the parts that keep their shape
def static():
    import build as B, kit as K
    from pxr import Usd, UsdGeom, Sdf
    src = Sdf.Layer.FindOrOpen(R + 'water.usdc'); S = K.stage(FD + 'static.usdc'); L = S.GetRootLayer()
    for n in ('Sand', 'Moat', 'PudBubbles'): Sdf.CopySpec(src, '/World/' + n, L, '/World/' + n)
    B.P.materials(); B.sandmats(); tx = B.tx; F = K.F; Gf = K.Gf; V3f = Gf.Vec3f
    water = dict(lace=tx('lace'), ripple=tx('ripple_nor'), still=tx('still_nor'), bubble=tx('bubble'), bubble_nor=tx('bubble_nor')); B.watermats(); K.shader('Moat', B.MDL, 'SeaWater', dict(**water, absorb=(F.Color3f, V3f(9., 5., 5.)), scatter=(F.Color3f, V3f(9., 8.5, 7.)), milk=(F.Float, .0))); K.pbr('Froth', (.95, .965, .97), .5); K.pbr('Drop', (.96, .98, 1.), .12)
    s = round(8.8 * FPS); Z = np.load(FD + 'pre_%04d.npz' % s)['Z']; B.ducks_at_sea(None, np.where(np.isnan(Z), -9, Z), None); S.GetPrimAtPath('/World/TailSpray').SetActive(False); B.lifted()
    j = json.load(open(R + 'joints.json')); j['sea'] = {k: {**v, 'root': np.array(UsdGeom.Xformable(S.GetPrimAtPath(k)).GetOrderedXformOps()[0].Get()).tolist()} for k, v in K.JOINTS.items() if 'Rest' not in k}; j['props'] = {k: np.array(UsdGeom.Xformable(S.GetPrimAtPath(k)).GetOrderedXformOps()[0].Get()).tolist() for k in ('/World/SurfBoard', '/World/FloatDrink')}; json.dump(j, open(FD + 'joints.json', 'w')); L.Save()
    # the sand: what of its wetness does not come from this wave
    m = UsdGeom.Mesh(S.GetPrimAtPath('/World/Sand')); v = np.array(m.GetPointsAttr().Get()); pv = lambda n: np.array(UsdGeom.PrimvarsAPI(m).GetPrimvar(n).Get(), np.float32); nz = B.nz; x, y, z = v.T; wet, gl, pud, sun = map(pv, ('wet', 'gloss', 'pud', 'sun')); nv = np.stack([nz(x, y, q) for q in (14., 18., 20., 5., 16.)]).astype(np.float32); td = B.tide(y).astype(np.float32)
    tone = 1 + .045 * nz(x, y, 3.) + .035 * nz(x, y, 12.) + .03 * nz(x, y, 45., B._n); dark = ramp(nz(x * 1.4, y * .5, 9.) + .5 * nz(x * 2, y * .7, 30.), 1.0, 2.4) * ramp(x, 2.4, 3.0) * (1 - ramp(x, 4.5, 7)); tint = tone[:, None] * (1 - dark[:, None] * np.array((.20, .22, .22)))
    q = sea.load(a['still']); sw = sea.Swash(q); sea.surface(q, sea.Ocean(), sw, None, ymax=6.); sea.whip(q, sw, ymax=3.); json.dump((sea.REFS['foam'], sea.REFS['whip']), open(FD + 'ref.json', 'w')); ed = sw.edge(y); w0, g0 = wetness(x, ed, ed, td, nv); dry = x > ed + .01; sub = dry & (gl < -.5); base = np.where((dry & ~sub)[:, None], sun, tint * np.exp(-sea.AB * np.maximum(0, -z)[:, None] * .9)); ws = np.where(dry & (wet > w0 + 2e-3), wet, 0); gs = np.where(dry & (gl > g0 + 2e-3), gl, 0); base = np.where(sub[:, None], sun, base)
    np.savez(FD + 'sand.npz', x=x, y=y, nv=nv, td=td, ws=ws.astype(np.float32), gs=gs.astype(np.float32), sub=sub, base=base.astype(np.float32)); print('[f] STATIC OK', len(x), flush=True)
def wetness(x, ed, el, td, nv):   # how wet the sand is and how whole the film on it: ed is the water's edge now, el lags behind when it falls back
    high = np.maximum(td, el + .18) + .025 * nv[0]; u = np.clip((x - el) / np.maximum(high - el, .1), 0, 1.6); wet = np.where(x < el, 1., np.where(u < 1, .99 - .22 * ramp(u, .15, .75) - .40 * ramp(u, .55, 1.), .37 * (1 - ramp(u, 1., 1.0 + .20 / np.maximum(high - el, .1) * (1 + .4 * nv[2]).clip(.4, 2))))); wet = np.clip(wet + .05 * nv[1] * (x > el) * (wet > .02) * (wet < .95), 0, 1); gl = np.where(x > el, 1 - ramp(u + .10 * nv[3] + .05 * nv[4], .10, .66), 1.); return wet, gl
# ---- one frame of water
def water(k):
    import kit as K
    from kit import mesh, primvar, normals, A3, UsdGeom, Vt, F
    out = FD + 'wat_%04d.usdc' % k
    if os.path.exists(out) and 'again' not in a: return k, 0
    t0 = time.time(); s = S0 + k; tm = T(k); G = W1; q = load(s); cam = np.array(CAM[k]['eye']); G['oc'].set_time(40 + tm - 8.8); G['big'].set_time(40 + tm - 8.8); sw = swash(s); tick = []; say = lambda m: tick.append('%s %.0f' % (m, time.time() - t0))
    V, Fc, Nn, Fo, foam = sea.surface(q, G['oc'], sw, None, ref=REF[0], ymax=15.); say('surface'); sfoam = lambda t: .34 + .66 * ramp(t, .12, 1.15); Fo = Fo * sfoam(sw.edge(V[:, 1]) - V[:, 0])
    rA, rB, wB = turns(s); bk = Back(min(rA, rB), s); S = K.stage(out[:-5] + '.tmp.usdc'); Looks = S.GetPrimAtPath('/World/Looks'); K.bind = lambda p, n: (K.UsdShade.MaterialBindingAPI.Apply(p), p.CreateRelationship('material:binding', False).SetTargets(['/World/Looks/' + n]))
    silt = lambda v: .30 * ramp(v[:, 0], -1.0, 1.6) * (.6 + .4 * np.tanh(G['nz'](v[:, 0], v[:, 1], 6.)))
    def flows(m, x, y, dx, near=None):
        for n, r, w in (('flow', rA, 0.), ('flow2', rB, wB)):
            X, Y = bk(x, y, s, r)
            if near is not None: X, Y = x + (X - x) * near, y + (Y - y) * near
            if n == 'flow' and m is None: st = X + dx, Y
            elif m is None: return st, (X + dx, Y, np.full(len(x), w))
            else: UsdGeom.PrimvarsAPI(m).CreatePrimvar(n, F.Float3Array, 'vertex').Set(A3(np.c_[X + dx, Y, np.full(len(x), w)]))
    def sheet(p, v, fc, n, fo, calm, si, near=None): m = mesh(p, v, fc, 'Sea', n, np.c_[v[:, 0] + .8 * v[:, 2], v[:, 1]]); primvar(m, 'foam', fo); primvar(m, 'calm', calm); primvar(m, 'silt', si); flows(m, v[:, 0], v[:, 1], .8 * v[:, 2] if near is None else 0, near); UsdGeom.PrimvarsAPI(m).CreatePrimvar('doNotCastShadows', F.Bool).Set(True)
    K.mesh.__globals__['bind'] = K.bind; tv = sw.edge(V[:, 1]) - V[:, 0]; sheet('/World/Surf', V, Fc, Nn, Fo, .45 * (1 - ramp(tv, sw.back, 1.3)), silt(V)); say('flow')
    O = sea.open_sea(G['oc'], G['big']); m, n = O.shape[:2]; quads = lambda m, n: (lambda i, j: np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1).reshape(-1, 4))(*np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij')); fq = quads(m, n); o = O.reshape(-1, 3); nn = normals(o, fq)
    if nn[:, 2].mean() < 0: fq = fq[:, ::-1]; nn = -nn
    m_ = mesh('/World/Sea', o, fq, 'Sea', nn, np.c_[o[:, 0] + .8 * o[:, 2], o[:, 1]]); [primvar(m_, n_, np.zeros(len(o), np.float32)) for n_ in ('foam', 'calm', 'silt')]; UsdGeom.PrimvarsAPI(m_).CreatePrimvar('doNotCastShadows', F.Bool).Set(True)
    sh = sw.sheet(-9.5, 9.5, .0055, 170); ss = sh.reshape(-1, 3); fs = quads(*sh.shape[:2]); sn = normals(ss, fs); t = sw.edge(ss[:, 1]) - ss[:, 0]; nz = G['nz']
    if sn[:, 2].mean() < 0: fs = fs[:, ::-1]; sn = -sn
    wid = .0085 * (1 + .6 * nz(ss[:, 0] * 0, ss[:, 1], 12.)).clip(.3, 2.2); line = .80 * np.exp(-((t - .003) / wid) ** 2) * ramp(nz(ss[:, 0] * .2, ss[:, 1], 21.) + .5 * nz(ss[:, 0] * 0, ss[:, 1], 60.), -1.1, .7); sfo = np.maximum(foam(ss) * sfoam(t), line); sheet('/World/Swash', ss, fs, sn, sfo, 1 - .55 * ramp(t, .15, sw.back), silt(ss) * .35 * ramp(t, .05, .30), .35 + .65 * ramp(t, .02, sw.back)); say('swash')
    for i, (v, fc, dn, core) in enumerate([w_ + (0,) for w_ in sea.whip(q, sw, refs=REF[1], ymax=12.)] + [w_ + (1,) for w_ in sea.whip(q, sw, refs=REF[1], ymax=12., lev=CORE)]):   # v5: an outer, see-through shell of white water and its dense core
        n_ = sea.nrm(v, fc); cx = v[fc[:, 0], 0]
        for nm, s_ in (('Break', cx < 0), ('Whip', cx >= 0)):
            if s_.any(): u, f2 = np.unique(fc[s_], return_inverse=True); st, fl2 = flows(None, v[u, 0], v[u, 1], 0.); m_ = mesh('/World/%s%d' % (nm + ('Core' if core else ''), i), v[u].astype(np.float32), f2.reshape(-1, 3).astype(np.int32), 'WhipCore' if core else 'Whip', n_[u], np.c_[st[0] + .7 * v[u, 2], st[1] + .5 * v[u, 2]]); primvar(m_, 'dens', dn[u]); UsdGeom.PrimvarsAPI(m_).CreatePrimvar('flow2', F.Float3Array, 'vertex').Set(A3(np.c_[fl2[0] + .7 * v[u, 2], fl2[1] + .5 * v[u, 2], fl2[2]]))
    say('whip')
    # drops and bubbles: the children of one simulated drop keep their places around it
    p, l, ph, uv, wid = q['wp'], q['wl'][:, 0].astype(np.float32), q['wphi'].astype(np.float32), q['wv'].astype(np.float32), q['wid'].astype(np.int64); bz = shore.bed(p[:, 0], p[:, 1]).astype(np.float32); near = (np.abs(p[:, 1]) < 9) & (p[:, 0] > -6.8); ND, NR = G['nd'], G['nr']; M = len(NR); ch = lambda i, c: (i * 2654435761 + c * 40503) % M; age = ramp(l, 0, .30)
    def pts(path, P, r, m): g = UsdGeom.Points.Define(S, path); g.CreatePointsAttr(A3(P)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy((r * 2).astype(np.float32))); g.SetWidthsInterpolation('vertex'); K.bind(g.GetPrim(), m)
    i = np.where(near & (ph > -.60) & (ph < 1.1) & (p[:, 2] > bz + .003))[0]; keep = ramp(foam(p[i].astype(np.float64)), .12, .45) > NR[ch(wid[i], 99)]; i = i[keep]   # lone drops of old foam read as grey noise on the swell; keep the dots where the foam is thick
    cap = float(a.get('froth', 3.6e6)); pr = min(1., cap / max(3 * len(i), 1)); P, Rr = [], []; run = 1 - .9 * ramp(p[i, 0], -.2, 1.2)
    for c in range(3): h = ch(wid[i], c); j = NR[h] < pr; e = ND[h[j]] * (.007 * run[j])[:, None]; e[:, 2] = np.abs(e[:, 2]) * np.where(run[j] < .5, .25, 1.); x = p[i[j]] + e; P.append(x); d = np.linalg.norm(x - cam, axis=1); Rr.append(.00044 * np.maximum(d, .75) ** .9 * (.45 + 1.1 * NR[(h[j] * 7 + 11) % M] ** 3) * age[i[j]])
    pts('/World/Froth', np.concatenate(P), np.concatenate(Rr), 'Froth'); nf = sum(map(len, P))
    i = np.where(near & (ph > .75) & (p[:, 2] > bz + .004 + .07 * ramp(p[:, 0], .2, .9)))[0]; A_, B_, Rs = [], [], []
    for c in range(4): h = ch(wid[i], 10 + c); D = ND[h]; x = p[i] + D * (.004 + .004 * c) + uv[i] * (NR[(h * 5 + 3) % M] - .5)[:, None] * .02; u = uv[i] * (1 + .12 * D[:, [1, 2, 0]]); r = NR[(h * 3 + 1) % M]; tt = np.minimum(.0012 + .0020 * NR[(h * 11 + 5) % M], .012 / np.maximum(np.linalg.norm(u, axis=1), 1e-3))[:, None]; A_.append(x - u * tt / 2); B_.append(x + u * tt / 2); Rs.append((.00022 + .0005 * r ** 3 + .0011 * r ** 28) * age[i])
    A_, B_, Rs = map(np.concatenate, (A_, B_, Rs)); A_ = sea.feather(A_)[0]; B_ = sea.feather(B_)[0]
    if len(A_): c = UsdGeom.BasisCurves.Define(S, '/World/Spray1'); c.CreateTypeAttr('linear'); c.CreatePointsAttr(A3(np.stack([A_, B_], 1).reshape(-1, 3))); c.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(A_), 2, np.int32))); c.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.repeat(Rs * 2, 2).astype(np.float32))); c.SetWidthsInterpolation('vertex'); K.bind(c.GetPrim(), 'Drop')
    mi = [np.zeros((0, 3), np.float32)]; nm = min(24, int(5e5 / max(len(i), 1)) + 1)
    for c in range(nm): h = ch(wid[i], 40 + c); j = NR[(h * 13 + 2) % M] < 5e5 / max(nm * len(i), 1); x = p[i[j]] + ND[h[j]] * np.array((.035, .035, .025), np.float32) - uv[i[j]] * (NR[(h[j] * 17 + 4) % M] * .03)[:, None]; mi.append(x[x[:, 2] > shore.bed(x[:, 0], x[:, 1]) + .03])
    mi = sea.feather(np.concatenate(mi))[0]; pts('/World/Mist', mi, np.full(len(mi), .00019, np.float32), 'Drop'); say('drops')
    D = G['sand']; x, y = D['x'], D['y']; ed = sw.edge(y); lag = np.interp(np.mod(y + WY / 2, WY), sw.y + WY / 2, G['lag'][s - FIRST] + (sw.e - edges()[s - FIRST])); lag = np.maximum(lag, ed); wet, gl = wetness(x, ed, lag, D['td'], D['nv']); wet = np.maximum(wet, D['ws']); gl = np.where((x < ed) | D['sub'], -1., np.maximum(gl, D['gs'])); tri = np.r_[fs[:, [0, 1, 2]], fs[:, [0, 2, 3]]]; ca = caustics(np.r_[V, ss.astype(np.float32)], np.r_[Fc, tri + len(V)], G['SUN']); und = ramp(ed - x, -.02, .06); cs = np.where(x > -4.4, ca(x, y), .95); thin = 1 - ramp(ed - x, sw.back * .7, sw.back * 1.4); cg = np.clip(.30 + .70 * cs + thin * 1.2 * (cs - 1), .50, 2.4); sun = D['base'] * ((1 - und) + und * cg)[:, None]
    ov = S.OverridePrim('/World/Sand'); api = UsdGeom.PrimvarsAPI(ov)
    for n_, v_, t_ in (('wet', wet, F.FloatArray), ('gloss', gl, F.FloatArray), ('sun', sun, F.Color3fArray)): w_ = api.CreatePrimvar(n_, t_, 'vertex'); w_.Set(A3(v_) if v_.ndim == 2 else Vt.FloatArray.FromNumpy(np.ascontiguousarray(v_, np.float32)))
    for n_ in ('Sea', 'Moat', 'Sand'): S.OverridePrim('/World/Looks/%s/S' % n_).CreateAttribute('inputs:time', F.Float).Set(float(tm - 8.8))
    S.RemovePrim('/World/Looks') if False else None; S.GetRootLayer().Save(); del S, c; say('sand'); os.replace(out[:-5] + '.tmp.usdc', out); print('[f] water %d (t %.3f) %.0fs: surface %d, froth %d, spray %d, mist %d | %s' % (k, tm, time.time() - t0, len(V), nf, len(A_), len(mi), ', '.join(tick)), flush=True); return k, time.time() - t0
W1 = {}; CAM = None; REF = None; CORE = float(a.get('core', 1.1))
def start():   # what every worker keeps in memory
    global CAM, REF
    import build as B
    r = np.random.default_rng(99); e = edges(); lag = e.copy()
    for j in range(1, len(e)): lag[j] = np.maximum(e[j], lag[j - 1] - .22 / FPS)
    W1.update(oc=sea.Ocean(), big=sea.Ocean(L=173., wind=5.2, fetch=2600., depth=6., toward=math.radians(4), seed=8, chop=.8), nz=B.nz, SUN=B.SUN, nd=r.normal(size=(1 << 21, 3)).astype(np.float32).clip(-2.6, 2.6), nr=r.random(1 << 21, dtype=np.float32), sand=dict(np.load(FD + 'sand.npz')), lag=lag); CAM = json.load(open(FD + 'cam.json')); REF = json.load(open(FD + 'ref.json'))
def frames(): return [int(q) for q in a['f'].split(',')] if 'f' in a else [k for o in ((0,) if 'step' in a else (0,)) for k in range(o, N, int(a.get('step', 1)))]
def main():
    if 'pre' in a: pre()
    if 'static' in a: static()
    if 'water' in a:
        from multiprocessing import Pool
        t0 = time.time(); todo = [k for k in frames() if not os.path.exists(FD + 'wat_%04d.usdc' % k) or 'again' in a]; n = min(int(a.get('n', 5)), max(len(todo), 1))
        if n == 1: start(); [water(k) for k in todo]
        else:
            with Pool(n, start, maxtasksperchild=40) as P: [None for _ in P.imap_unordered(water, todo)]
        print('[f] WATER OK', len(todo), '%.0fs' % (time.time() - t0), flush=True)
if __name__ == '__main__': main()
