"""Everything on the beach that is not sand, water or duck. Each function builds one prop under a path, at real size for a 25 cm robot."""
import math, numpy as np
import kit as K
from kit import *
def materials():
    for n, (b, c) in BODY.items(): pbr('Body_' + n, b, .30, coat=True); pbr('Acc_' + n, c, .32, coat=True)
    for n, c in dict(Red=(.55, .050, .040), White=(.90, .88, .83), Teal=(.02, .42, .44), Yellow=(.98, .66, .08), Blue=(.03, .16, .50), Coral=(.95, .30, .20), Navy=(.02, .05, .16), Green=(.06, .42, .16)).items():
        pbr('Cloth' + n, c, .88, dif='weave_dif', nor='weave_nor', scale=13, bump=.7); pbr('Plastic' + n, c, .30, coat=True); pbr('Vinyl' + n, c, .16, coat=True, nor='lump_nor', scale=2.2, bump=.10); pbr('Terry' + n, c, .97, dif='terry_dif', nor='terry_nor', scale=6.5, bump=1.2); pbr('Paint' + n, c, .42, dif='paintwood_dif', nor='wood_nor', scale=2.6, bump=.35)
    pbr('Wood', (1, 1, 1), .50, dif='wood_dif', nor='wood_nor', scale=3.4, bump=.6); pbr('Drift', (1, 1, 1), .85, dif='drift_dif', nor='wood_nor', scale=2.4, bump=1.2); pbr('Bark', (1, 1, 1), .88, dif='bark_dif', nor='bark_nor', bump=1.2); pbr('Straw', (1, 1, 1), .78, dif='straw_dif', nor='straw_nor', scale=5.5, bump=1.1); pbr('Leaf', (1, 1, 1), .42, dif='leaf_dif'); pbr('LeafDry', (1.5, 1.0, .9), .8, dif='leaf_dif'); pbr('Nut', (.16, .085, .035), .7, dif='paintwood_dif', nor='bark_nor', scale=6)
    pbr('BucketBlue', (.050, .155, .30), .42, nor='lump_nor', scale=9, bump=.12)
    pbr('FlagDuck', (1, 1, 1), .85, dif='flag_duck', nor='weave_nor', bump=.4); import snacks; snacks.materials()
    pbr('StrawUV', (1, 1, 1), .78, dif='straw_dif', nor='straw_nor', bump=1.1)
    pbr('Metal', (.80, .81, .83), .22, 1.); pbr('Rope', (.74, .60, .40), .9, nor='weave_nor', scale=40); pbr('Black', (.012, .012, .014), .30, coat=True); pbr('Rubber', (.03, .03, .035), .65); pbr('Lens', (.035, .030, .045), .05, .3, coat=True); pbr('LensHot', (.30, .05, .16), .05, .6, coat=True); pbr('Ice', (.80, .90, .95), .05, coat=True)
    pbr('Wax', (.80, .78, .72), .55); pbr('SandCrumb', (.98, .96, .94), .92, dif='sand5_dif', nor='sand5_nor', scale=4., bump=.8); pbr('WeedDry', (.17, .12, .06), .8); pbr('Kelp', (.13, .095, .025), .28, coat=True); pbr('StoneD', (.12, .12, .125), .45, nor='lump_nor', scale=6); pbr('StoneR', (.42, .27, .20), .6, nor='lump_nor', scale=6); pbr('CastleSand', (.80, .77, .73), .88, dif='sand_dif', nor='sand_nor', scale=2.5, bump=1.5); pbr('ShellP', (.90, .62, .52), .34, coat=True); pbr('ShellW', (.90, .84, .74), .38, coat=True); pbr('ShellB', (.46, .27, .17), .36, coat=True); pbr('Star', (.86, .30, .09), .75, nor='lump_nor', scale=14); pbr('Weed', (.10, .085, .02), .35); pbr('Grass', (.30, .36, .12), .6); pbr('GrassD', (.62, .52, .28), .7); pbr('Petal', (.95, .16, .34), .55); pbr('PetalY', (1., .72, .10), .55); pbr('PetalW', (.95, .92, .88), .55); pbr('Lime', (.55, .80, .12), .35, coat=True); pbr('Drink', (.98, .36, .08), .08, coat=True); pbr('Stone', (.33, .31, .29), .6, nor='lump_nor', scale=6)
    for n in 'abcd': pbr('Board_' + n, (1, 1, 1), .34, dif='board_' + n)
    for n in ('guard', 'rules'): pbr('Sign_' + n, (1, 1, 1), .45, dif='sign_' + n)
    shader('Glass', 'OmniGlass.mdl', 'OmniGlass', dict(glass_color=(F.Color3f, Gf.Vec3f(.96, .99, .98)), glass_ior=(F.Float, 1.45), thin_walled=(F.Bool, True)))
def quad(p, P, m): return mesh(p, P, np.array([[0, 1, 2, 3]]), m, None, np.array([(0, 0), (1, 0), (1, 1), (0, 1)]))   # corners from lower left, anticlockwise
def umbrella(p, M, R=.46, H=.74, cols=('ClothRed', 'ClothWhite'), tilt=13):
    xf(p, M); tube(p + '/pole', [(0, 0, z) for z in np.linspace(-.12, H * .62, 8)], .0085, 'PlasticWhite', 32); lathe(p + '/joint', bev([(1e-4, 0), (.014, 0), (.014, .035), (.011, .05), (1e-4, .05)]), 'Metal', (0, 0, H * .60)); q = p + '/top'; xf(q, trs((0, 0, H * .62), ry=tilt)); h = H * .38; tube(q + '/pole', [(0, 0, 0), (0, 0, h)], .0075, 'PlasticWhite', 32); N = 8; nr, na = 26, 15
    prof = lambda s: h - .205 * s ** 1.55 - .02 * s
    for k in range(N):      # eight gores, pulled tight between the ribs
        s = np.linspace(.015, 1, nr)[:, None]; u = np.linspace(0, 1, na)[None]; a = (k + u) * 2 * math.pi / N; sag = 4 * u * (1 - u); r = R * s * (1 - .030 * sag * s ** 2); P = np.dstack(np.broadcast_arrays(r * np.cos(a), r * np.sin(a), prof(s) - .020 * sag * s ** 1.5)); slab(q + '/g%d' % k, P[:, ::-1], .0012, cols[k % 2], np.dstack(np.broadcast_arrays(u, s)))
        v = np.linspace(0, 1, 40); b = (k + v) * 2 * math.pi / N; sg = 4 * v * (1 - v); rr = R * (1 - .030 * sg); d = .030 * (.62 + .38 * np.abs(np.sin(v * math.pi * 2.5))); zz = prof(1) - .020 * sg; wob = .004 * np.sin(v * 17 + k)
        P = np.stack([np.c_[(rr + .001 + wob * t) * np.cos(b), (rr + .001 + wob * t) * np.sin(b), zz - d * t] for t in np.linspace(0, 1, 6)]); slab(q + '/v%d' % k, P[:, ::-1], .0010, cols[(k + 1) % 2])   # the valance
        a0 = k * 2 * math.pi / N; s = np.linspace(.02, 1.0, 24); tube(q + '/rib%d' % k, np.c_[R * s * math.cos(a0), R * s * math.sin(a0), [prof(x) - .006 for x in s]], .0022, 'Metal', 10); tube(q + '/str%d' % k, [(0, 0, h * .42), (R * .50 * math.cos(a0), R * .50 * math.sin(a0), prof(.5) - .008)], .0017, 'Metal', 10); sph(q + '/tip%d' % k, (R * math.cos(a0), R * math.sin(a0), prof(1) - .005), .0048, cols[0].replace('Cloth', 'Plastic'), 20)
    cyl(q + '/hub', (0, 0, h * .40), .014, .022, 'Metal'); lathe(q + '/fin', bev([(1e-4, h + .034), (.006, h + .030), (.0085, h + .020), (.005, h + .010), (.013, h + .004), (.014, h - .002), (1e-4, h - .002)]), 'PaintWhite')
CHAIR_A, CHAIR_B = np.array((-.135, .236)), np.array((.101, .0300))   # the two bars that carry the cloth: top of the back, front rail (x, z)
def chair(p, M, cloth=('ClothTeal', 'ClothWhite'), load=None):
    """low folding beach chair, sits facing +x. load: points of whoever sits in it, in the chair's frame. The cloth is then pulled tight under them."""
    xf(p, M); W = .108; A, B = CHAIR_A, CHAIR_B; A2, B2 = np.array((.102, .008)), np.array((-.145, .010)); X = np.linalg.solve(np.array([A2 - A, -(B2 - B)]).T, B - A); X = A + (A2 - A) * X[0]; on = lambda a, b, x: a + (b - a) * (x - a[0]) / (b[0] - a[0]); r0, u1 = on(A, A2, -.088), on(B, B2, .052)
    for s in (-1, 1):
        y = s * W; k = s + 1; beam(p + '/a%d' % k, (A[0], y, A[1]), (A2[0], y, A2[1]), .011, .017, 'Wood'); beam(p + '/b%d' % k, (B[0], y - s * .012, B[1]), (B2[0], y - s * .012, B2[1]), .010, .015, 'Wood')
        beam(p + '/r%d' % k, (r0[0] - .010, y + s * .012, r0[1] + .006), (.072, y + s * .012, r0[1] - .030), .019, .008, 'Wood', .003); beam(p + '/u%d' % k, (.060, y + s * .012, r0[1] - .029), (u1[0], y + s * .012, u1[1] - .004), .009, .012, 'Wood')
        for q, (c, w) in enumerate(((X, .020), (r0, .020), (u1, .022))): cyl_(p + '/pin%d%d' % (k, q), (c[0], y - s * w, c[1]), (c[0], y + s * .019, c[1]), .0034, 'Metal')
    for k, (x, z) in enumerate((A, B, on(A2, A, .098), on(B2, B, -.130))): cyl_(p + '/bar%d' % k, (x, -W - .006, z), (x, W + .006, z), .0064 if k < 2 else .0052, 'Wood')
    g, n = np.linspace(0, 1, 141), 6; a, b = A + (.0045, .0060), B + (.0015, .0070)   # the cloth goes over the top of both bars
    slack = (1 - g)[:, None] ** 2 * a + (2 * g * (1 - g))[:, None] * np.array((.010, .010)) + (g * g)[:, None] * b
    def under(L):   # the tight string below a set of points: their lower hull, from bar to bar
        Q = np.r_[[a], L[np.argsort(L[:, 0])], [b]]; Q = Q[(Q[:, 0] >= a[0]) & (Q[:, 0] <= b[0])]; h = []
        for q in Q:
            while len(h) > 1 and np.cross(h[-1] - h[-2], q - h[-2]) <= 0: h.pop()
            h.append(q)
        h = np.array(h); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; print('[chair] cloth %.0f mm, straight line %.0f mm, lowest point %.0f mm' % (l[-1] * 1e3, np.linalg.norm(b - a) * 1e3, h[:, 1].min() * 1e3), flush=True); return np.c_[np.interp(g * l[-1], l, h[:, 0]), np.interp(g * l[-1], l, h[:, 1])]
    if load is None: mid = edge = slack
    else:
        mid = under(load[:, [0, 2]] - (0, .0022)); m2 = mid.copy()
        for _ in range(6): m2[1:-1] = .5 * m2[1:-1] + .25 * (m2[:-2] + m2[2:])
        mid = np.c_[m2[:, 0], np.minimum(m2[:, 1], np.interp(m2[:, 0], mid[:, 0], mid[:, 1]))]; edge = .80 * mid + .20 * (a + (b - a) * g[:, None])
    half = W - .016; wrap = lambda y: np.clip((np.abs(y) - .074) / (half - .074), 0, 1) ** 1.5
    for k in range(n):
        y = np.linspace(-half + k * 2 * half / n, -half + (k + 1) * 2 * half / n, 9); fold = lambda v: .0011 * np.sin(v * 190 + 1.) * np.sin(g * math.pi) ** 2 * np.sin(g * 9 + v * 20); slab(p + '/c%d' % k, np.stack([np.c_[mid[:, 0] * (1 - wrap(v)) + edge[:, 0] * wrap(v), np.full(len(g), v), mid[:, 1] * (1 - wrap(v)) + edge[:, 1] * wrap(v) - np.abs(fold(v))] for v in y], 1), .0016, cloth[k % 2])
    for q, c in enumerate((A, B)): t = np.linspace(-.6, 2 * math.pi - 1.2, 30) + (2.2 if q == 0 else .9); slab(p + '/w%d' % q, np.stack([np.c_[c[0] + .0082 * np.cos(t), np.full(30, v), c[1] + .0082 * np.sin(t)] for v in np.linspace(-half, half, 40)], 1), .0014, cloth[0])
def cyl_(p, a, b, r, m, n=24): tube(p, np.linspace(a, b, 4), r, m, n)
def towel(p, H, x, y, rz, L=.46, W=.22, cols=('TerryCoral', 'TerryWhite', 'TerryYellow'), seed=0):   # lies on the sand H(x, y)
    xf(p); r = np.random.default_rng(seed); ph = r.uniform(0, 6, 6); nb = 11; ca, sa = math.cos(rz), math.sin(rz); pat = [0, 1, 0, 1, 2, 2, 2, 1, 0, 1, 0]
    def P(u, v): a = (u - .5) * L; b = (v - .5) * W + .006 * np.sin(u * 7 + ph[0]); X = x + a * ca - b * sa; Y = y + a * sa + b * ca; e = np.minimum(np.minimum(u, 1 - u) * L, np.minimum(v, 1 - v) * W); return np.dstack([X, Y, H(X, Y) + .0055 + .0035 * np.maximum(0, np.sin(u * 9 + v * 4 + ph[1]) * np.sin(v * 6 - u * 5 + ph[2])) + .010 * np.exp(-((u - .30 - .1 * v) / .025) ** 2) * (.5 + .5 * np.sin(v * 5 + ph[3])) - .003 * np.exp(-e / .01)])
    for k in range(nb): v, u = np.meshgrid(np.linspace(0, 1, 60), np.linspace(k / nb, (k + 1) / nb, 14)); slab(p + '/b%d' % k, P(u, v), .0042, cols[pat[k]])
    for e in (0, 1): n = 130; v = np.linspace(.01, .99, n); q = P(np.full((1, n), float(e)), v[None])[0]; strands(p + '/fr%d' % e, q, np.c_[np.full(n, (e * 2 - 1) * ca) + r.normal(size=n) * .25, np.full(n, (e * 2 - 1) * sa) + r.normal(size=n) * .25, np.full(n, -.12)], r.uniform(.012, .018, n), cols[1], .0016)
def board(p, M, tex, L=.62, W=.165, t=.017, rocker=.045):   # surfboard along +x, deck up, with three fins and a stringer; the origin is the middle of the bottom
    xf(p, M); n, k = 90, 28; s = np.linspace(0, 1, n); w = np.clip((np.sin(np.pi * np.clip(.07 + .93 * s, 0, 1) ** .80)) ** .62, 0, 1); w[-1] = .012; w = w * (1 - .0 * s); x = (s - .5) * L; z0 = rocker * (np.clip((s - .55) / .45, 0, 1) ** 2.2 + .30 * np.clip((.22 - s) / .22, 0, 1) ** 2); th = t * np.clip(np.sin(np.pi * np.clip(.06 + .90 * s, 0, 1)) ** .5, .12, 1); V, N, UV, f = [], [], [], []
    for i in range(n):
        for j in range(k + 1): a = j / k * 2 * math.pi; cy = math.copysign(abs(math.cos(a)) ** .62, math.cos(a)); sz = math.copysign(abs(math.sin(a)) ** .95, math.sin(a)); V.append((x[i], cy * w[i] * W / 2, z0[i] + th[i] * (.5 + .5 * sz))); UV.append((.5 + cy * w[i] * .5, s[i]))
    f = np.array([(i * (k + 1) + j, (i + 1) * (k + 1) + j, (i + 1) * (k + 1) + j + 1, i * (k + 1) + j + 1) for i in range(n - 1) for j in range(k)]); V = np.array(V); mesh(p + '/b', V, f[:, ::-1], 'Board_' + tex, normals(V, f[:, ::-1]), np.array(UV))
    for q, (fx, fy, fs) in enumerate(((.055, 0, 1.), (.10, .042, .8), (.10, -.042, .8))):
        g = np.linspace(0, 1, 12); le = np.c_[.030 - .030 * g ** 1.3 - .012 * g, -.042 * g] * fs; te = np.c_[-.006 - .022 * g ** .7, -.042 * g] * fs; P = np.stack([np.stack([np.c_[a[:, 0], np.full(12, 0.), a[:, 1]] for a in (le, le * .5 + te * .5, te)], 1)])[0]; P = P + np.array((-L / 2 + fx, fy, z0[8] + .002)); slab(p + '/fin%d' % q, P, .0030, 'Black')
    lathe(p + '/plug', bev([(1e-4, 0), (.006, 0), (.006, .0018), (1e-4, .0018)], .0006), 'Black', (-L / 2 + .035, 0, z0[5] + th[5] - .0004)); g = np.random.default_rng(5); m = 2600; c = np.c_[g.uniform(.15, .62, 46), g.normal(size=46) * .13]; q = g.integers(0, 46, m); u = np.clip(c[q, 0] + g.normal(size=m) * .020, .10, .70); y = np.clip((c[q, 1] + g.normal(size=m) * .050) * W, -.34 * W, .34 * W); f_ = lambda a: np.interp(u, s, a)   # wax, rubbed on in patches
    r_ = .0004 + .0016 * g.random(m) ** 3; inst(p + '/wax', [lambda q_: lumpball(q_, (0, 0, 0), 1, 'Wax', 12, .22)], np.c_[f_(x), y, f_(z0) + f_(th) * (.5 + .5 * np.sqrt(np.clip(1 - (2 * np.abs(y) / W / f_(w)) ** 3, 0, 1))) - .0003], np.zeros(m), np.c_[r_ * g.uniform(.7, 1.5, m), r_, np.full(m, .00030)])
    return lambda u: (np.interp(u, s, x), np.interp(u, s, z0 + th))
def ball(p, M, R=.062):
    xf(p, M); cs = ['VinylRed', 'VinylWhite', 'VinylBlue', 'VinylWhite', 'VinylYellow', 'VinylWhite']
    for k in range(6):
        A, B = np.meshgrid(np.linspace(.16, math.pi - .16, 40), np.linspace(k, k + 1, 14) * math.pi / 3, indexing='ij'); n = np.dstack([np.sin(A) * np.cos(B), np.sin(A) * np.sin(B), np.cos(A)]); e = np.minimum(np.linspace(0, 1, 14), 1 - np.linspace(0, 1, 14)); P = n * R * (1 - .012 * np.exp(-e / .05))[None, :, None]; grid(p + '/g%d' % k, P, cs[k]); a = np.linspace(.16, math.pi - .16, 40); tube(p + '/s%d' % k, np.c_[np.sin(a) * math.cos(k * math.pi / 3), np.sin(a) * math.sin(k * math.pi / 3), np.cos(a)] * R * .992, .0007, 'VinylWhite', 8)
    for s in (-1, 1): a = np.linspace(0, .17, 10); lathe(p + '/cap%d' % (s + 1), [(max(1e-5, R * 1.003 * math.sin(q)), s * R * 1.003 * math.cos(q)) for q in (a if s < 0 else a[::-1])], 'VinylWhite')
    lathe(p + '/valve', bev([(.0052, -.001), (.0052, .0022), (.003, .003), (1e-4, .003)], .0006), 'VinylWhite', (0, 0, R))
def swimring(p, M, R=.098, t=.036, cols=('VinylCoral', 'VinylWhite')): xf(p, M); ring(p + '/r', (0, 0, 0), R, t, cols, 160, 36, col=lambda u, v: (np.floor(u * 12) % 2).astype(int)); ring(p + '/seam', (0, 0, 0), R + t, .0009, 'VinylWhite', 160, 8); lathe(p + '/valve', bev([(.005, 0), (.005, .006), (.0035, .009), (1e-4, .009)], .001), 'VinylWhite', (R * .72, R * .72, t * .93))
def bucket(p, M, col='PlasticRed', R=.042, H=.062, full=True):
    xf(p, M); o = [(1e-4, 0), (R * .74, 0), (R * .96, H - .008), (R * 1.10, H - .008), (R * 1.10, H), (R * .97, H), (R * .93, H - .002), (R * .72, .003), (1e-4, .003)]; lathe(p + '/b', bev(o, .0016), col, n=96)
    for z in (.30, .62): r = R * (.74 + .22 * z * H / (H - .008)); ring(p + '/h%d' % int(z * 10), (0, 0, z * H), r + .0004, .0013, col, 96, 10)
    a = np.linspace(0, math.pi, 50); tube(p + '/w', np.c_[R * 1.10 * np.cos(a), np.full(50, 0.) + .35 * H * np.sin(a), H - .004 + .62 * H * np.sin(a)], .0014, 'PlasticWhite', 12)
    for s in (-1, 1): sph(p + '/k%d' % (s + 1), (s * R * 1.10, 0, H - .004), .0038, 'PlasticWhite', 20)
    if full: s = np.linspace(0, 1, 18); lathe(p + '/sand', [(max(1e-4, R * .95 * (1 - q)), H - .006 + .016 * q ** .7) for q in s], 'CastleSand')
def spade(p, M, col='PlasticBlue'):   # handle up +z, blade at the origin. One moulded piece: blade, socket, shaft and a D-grip, all overlapping so nothing floats
    xf(p, M); u, v = np.meshgrid(np.linspace(-1, 1, 17), np.linspace(0, 1, 18)); w = .024 * np.where(v < .35, np.sqrt(np.clip(1 - ((.35 - v) / .35) ** 2, 0, 1)) * .98 + .02, 1); slab(p + '/b', np.dstack([.010 * (u ** 2) - .003, u * w, v * .050])[:, ::-1], .0022, col)
    lathe(p + '/n', bev([(1e-4, .028), (.0040, .028), (.0060, .040), (.0060, .050), (.0044, .060), (1e-4, .060)], .0012), col, (-.0012, 0, 0))   # the socket: grips the top of the blade and flares into the shaft
    tube(p + '/h', [(0, 0, .046), (0, 0, .118)], .0042, col, 24)
    lathe(p + '/y', bev([(1e-4, .108), (.0044, .108), (.0060, .120), (.0068, .124), (1e-4, .124)], .0015), col, (0, 0, 0))   # where the shaft splits into the grip
    hw, z0, z1, rc = .0175, .121, .150, .0060   # D-grip: a rounded rectangle, both legs grown out of the shaft top
    P = [(0, 0, z0), (0, .009, z0 + .0006), (0, hw - .0012, z0 + .0050)] + [(0, hw - rc + rc * math.cos(a), z1 - rc + rc * math.sin(a)) for a in np.linspace(0, math.pi / 2, 8)] + [(0, -(hw - rc) - rc * math.sin(a), z1 - rc + rc * math.cos(a)) for a in np.linspace(0, math.pi / 2, 8)] + [(0, -hw + .0012, z0 + .0050), (0, -.009, z0 + .0006), (0, 0, z0)]
    P = np.array(P); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, L[-1], 120); P = np.c_[np.interp(q, L, P[:, 0]), np.interp(q, L, P[:, 1]), np.interp(q, L, P[:, 2])]
    for _ in range(3): P[1:-1] = .5 * P[1:-1] + .25 * (P[:-2] + P[2:])
    tube(p + '/g', P, .0034, col, 16, cap=False)
def rough(p, P, m, amp=.00016, seed=0, slump=0., holes=(), slits=(), chips=0, ch=.0016):
    """rotate a profile into a packed-sand solid: trowel-smooth, millimetre grain only. holes: arched windows carved in, as (angle, sill height, width, height);
    slits: arrow slits, same form; chips: how many bits have broken off the top edge (v5: the old version was lumpy, this one is crisp)"""
    r = np.random.default_rng(seed); P = np.asarray(P, float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; s = np.linspace(0, L[-1], max(24, int(L[-1] / .0006))); R_, Z = np.interp(s, L, P[:, 0]), np.interp(s, L, P[:, 1]); n = 360; a = np.arange(n) * 2 * math.pi / n; q = r.normal(size=(len(s), n)); f = np.fft.fft2(q); k = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(len(s)) * len(s))); q = np.real(np.fft.ifft2(f * np.exp(-(k / 70) ** 2))); q /= q.std(); e = amp * np.clip(q, -2.5, 2.0) * np.clip(R_ / .01, 0, 1)[:, None]
    if slump: lo = np.exp(-np.maximum(Z, 0) / .010)[:, None]; w = np.real(np.fft.ifft2(f * np.exp(-(k / 9) ** 2))); w /= w.std(); e = e + slump * lo * (1 + .25 * w)   # the damp foot has spread a little where it was patted down
    side = (R_ > R_.max() * .80)[:, None] * (Z < Z.max() - .003)[:, None]
    for (a0, z0, w, h) in list(holes) + list(slits):   # carved: straight-sided, flat sill, round head, about 7 mm deep, edges cut clean
        u = np.abs((a - a0 + math.pi) % (2 * math.pi) - math.pi)[None] * R_[:, None]; zz = Z[:, None] - z0; d = np.where(zz < h - w / 2, np.maximum(u - w / 2, -zz), np.hypot(u, zz - (h - w / 2)) - w / 2); dep = .0072 if w > .004 else .0055; e = np.where(side & (d < 0), -dep * np.clip(-d / .00035, 0, 1), e)
    top = Z.max(); rim = np.clip(1 - (top - Z) / .010, 0, 1)[:, None] * (R_ > R_.max() * .6)[:, None]
    for _ in range(chips):   # a bite out of the rim: a sharp scoop, as if a crumb broke away
        a0, sz, dp = r.uniform(0, 2 * math.pi), r.uniform(.004, .009), r.uniform(.0015, .0035); u = np.abs((a - a0 + math.pi) % (2 * math.pi) - math.pi)[None] * R_[:, None]; zz = (top - Z)[:, None]; dd = np.hypot(u / sz, zz / (sz * .7)); e = e - rim * dp * np.clip(1 - dd, 0, 1) ** .6
    grid(p, np.dstack([(R_[:, None] + e) * np.cos(a), (R_[:, None] + e) * np.sin(a), Z[:, None] + .15 * e]), m, closed=True)
def moulded(R, H, rings=3, e=.0007, flare=1.05):
    """profile of a tower packed in a slightly tapered bucket: straight sides with the ridge lines of the mould, a sharp top edge"""
    P = [(R * flare * 1.02, -.012), (R * flare, 0.)]; zs = np.linspace(0, H, rings + 1)
    for i in range(rings):
        z0, z1 = zs[i], zs[i + 1]; r0, r1 = R * (1.02 - .05 * z0 / H), R * (1.02 - .05 * z1 / H); P += [(r0, z0 + .0016), (r1, z1 - .0016)]
        if i < rings - 1: P += [(r1 - .0011, z1 - .0006), (r1 - .0011, z1 + .0006)]   # a groove where two layers of packed sand meet
    P += [(R * .97, H), (1e-4, H)]; return bev(P, e)
def tower(p, c, R, H, seed, cren=8, cone=False, m='CastleSand', ramp_=False):
    g = np.random.default_rng(seed + 40); xf(p, trs(c)); ground = abs(c[2]) < 1e-6
    win = [(k * 2.1 + seed, H * (.40 + .22 * (k % 2)), min(.0080, R * .30), min(.0135, R * .48)) for k in range(3 if R > .02 else 1)]; sl = [(k * 2.1 + seed + 1.05, H * (.30 + .30 * (k % 2)), .0026, min(.012, R * .45)) for k in range(3 if R > .02 else 2)]
    rough(p + '/b', moulded(R, H, 3 if H > .06 else 2), m, .00016, seed, .0018 if ground else 0., win, sl, 3 if R > .02 else 1)
    for k in range(cren):   # merlons: cut square with a trowel, one or two have lost a corner
        a = k * 2 * math.pi / cren + .2; xf(p + '/c%d' % k, trs((R * .86 * math.cos(a), R * .86 * math.sin(a), H + .0050), math.degrees(a))); hurt = g.random() < .18; sz = (R * .26, R * .50 * (.72 if hurt else 1), .0110 * (.75 if hurt else 1))
        rbox(p + '/c%d/m' % k, (0, R * .07 * hurt, -.0005 * hurt), sz, m, .0007)
    if cone: rough(p + '/cone', bev([(R * .80, H - .002), (R * .80, H + .003), (.0015, H + R * 1.9), (1e-4, H + R * 1.9)], .0012), m, .00014, seed + 9)
    if ramp_:   # a stair carved round the outside, one full turn from the foot to just under the top
        n = 30; a = np.linspace(0, 2 * math.pi * .92, n) + seed; z = np.linspace(.006, H - .018, n); xf(p + '/stairs')
        for i in range(n): xf(p + '/stairs/s%d' % i, trs(((R * 1.02 + .0045) * math.cos(a[i]), (R * 1.02 + .0045) * math.sin(a[i]), z[i] / 2), math.degrees(a[i]))); rbox(p + '/stairs/s%d/m' % i, (0, 0, 0), (.0100, .0085, z[i] + .0012), m, .0006)
        rough(p + '/rail', [(R * 1.02 + .0098, 0.), (R * 1.02 + .0098, .0015), (1e-4, .0015)], m, .0001, seed + 3)
def pennant(L, H, t=0., ph=0., swallow=False, nu=49, nv=15):
    """A cloth flag at time t: waves run out from the pole and grow, the free end sags. x out from the pole, z down from its top edge."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); w = u ** .8; q = 8.6 * u - 9. * t + ph + .8 * v; y = L * (.115 * w * np.sin(q) + .035 * w * np.sin(2.1 * q + 1.3 + 2 * v)); z = -v * H - L * (.10 * u ** 2 + .020 * u * np.sin(q * .5 + 1))
    if swallow: x = u * L * (1 - .24 * u ** 3 * (1 - np.abs(2 * v - 1)))
    else: x = u * L; z = -H * .5 - (v - .5) * H * (1 - u * .95) - L * (.10 * u ** 2 + .020 * u * np.sin(q * .5 + 1))
    x = x - L * .045 * u * (1 + np.cos(2 * q)) * .5; return np.dstack([x + .0014, y, z])
FLAGS = {}
def flag(p, c, h=.075, col='ClothRed', wind=100, L=.036, H=.024, swallow=False, ph=0., face=None):
    """a cloth flag tied to a wooden pole, with a sleeve along the pole and a cord at each end"""
    xf(p, trs(c, wind)); tube(p + '/p', [(0, 0, -.018), (0, 0, h)], np.array([.00165, .00135]), 'Wood', 14); sph(p + '/k', (0, 0, h + .0008), .0027, 'PlasticYellow', 20); P = pennant(L, H, 0., ph, swallow) + (0, 0, h - .0035); u, v = np.meshgrid(np.linspace(0, 1, P.shape[1]), np.linspace(1, 0, P.shape[0])); slab(p + '/f', P, .0005, face or col, np.dstack([u, v])); FLAGS[p] = (L, H, ph, swallow, h - .0035)
    tube(p + '/s', [(0, 0, h - .0030), (0, 0, h - .0040 - H)], .00205, col, 14); tube(p + '/hem', P[-1], .00042, col, 6); tube(p + '/hem2', P[0], .00042, col, 6)
    for k, z in enumerate((h - .0022, h - .0050 - H)): ring(p + '/c%d' % k, (0, 0, z), .0017, .00055, 'Rope', 24, 8)
def castle(p, M):
    xf(p, M); D = [(-.085, -.080, .030, .085, 0), (-.085, .080, .030, .085, 0), (.085, -.080, .027, .070, 0), (.085, .080, .027, .070, 0)]
    for k, (x, y, R, H, c) in enumerate(D): tower(p + '/t%d' % k, (x, y, 0), R, H, k + 1)
    tower(p + '/keep', (-.012, 0, 0), .052, .098, 7, 10, ramp_=True); tower(p + '/keep2', (-.012, 0, .096), .032, .060, 8, 8, True); tower(p + '/turret', (-.040, .046, .050), .017, .095, 12, 6, True); tower(p + '/turret2', (.032, -.036, .040), .015, .080, 13, 6, True)
    for k, (a, b) in enumerate((((-.085, -.080), (-.085, .080)), ((-.085, -.080), (.085, -.080)), ((-.085, .080), (.085, .080)), ((.085, -.080), (.085, -.015)), ((.085, .015), (.085, .080)))):
        a, b = np.array(a), np.array(b); L = np.linalg.norm(b - a); ang = math.atan2(*(b - a)[::-1]); xf(p + '/w%d' % k, trs((*(a + b) / 2, 0), math.degrees(ang))); wall(p + '/w%d/m' % k, L, .022, .050, k); m = int(L / .019)
        for j in range(m): rbox(p + '/w%d/c%d' % (k, j), ((j + .5) / m * L - L / 2, 0, .0548), (.0092, .0175, .0105), 'CastleSand', .0006)
    xf(p + '/gate', trs((.088, 0, 0))); a = np.linspace(0, math.pi, 30); tube(p + '/gate/a', np.r_[[(0, .0205, -.01)], np.c_[0 * a, .0205 * np.cos(a), .030 + .0205 * np.sin(a)], [(0, -.0205, -.01)]], .0042, 'CastleSand', 18); rbox(p + '/gate/d', (-.004, 0, .020), (.006, .034, .050), 'Wood', .002)
    for k, (x, y, z, c, w) in enumerate(((-.012, 0, .200, 'ClothRed', 92), (-.085, -.08, .080, 'ClothYellow', 99), (-.085, .08, .080, 'ClothTeal', 88), (.085, -.08, .065, 'ClothTeal', 95), (.085, .08, .065, 'ClothYellow', 102))): flag(p + '/fl%d' % k, (x, y, z), .058 if k else .088, c, w, *((.034, .022, False) if k else (.054, .036, True)), k * 1.7, None if k else 'FlagDuck')
    drips(p + '/drips'); rubble(p + '/rubble')
    g = np.random.default_rng(12)
    for k, y in enumerate((-.074, -.062, -.049, -.037, .036, .047, .061, .073)): shell(p + '/sh%d' % k, trs((.1085 + .004 * g.random(), y + g.normal() * .0015, .0085 + .006 * g.random()), g.uniform(-25, 25), g.uniform(.22, .33), 78 + g.uniform(-14, 10), g.uniform(-35, 35)), (0, 1, 0, 2, 1, 0, 0, 1)[k])
def drips(p, seed=5):   # wet sand let run from a beak: rows of soft blobs, smaller towards the top, on the walls and as little spires
    g = np.random.default_rng(seed); P_, S_ = [], []
    def run(x, y, z, h, r0, lean=(0, 0)):
        t = 0.
        while t < 1: r = r0 * (1 - .72 * t) * g.uniform(.8, 1.15); P_.append((x + lean[0] * t + g.normal() * r * .22, y + lean[1] * t + g.normal() * r * .22, z + h * t)); S_.append((r, r * g.uniform(.85, 1.1), r * g.uniform(.6, .85))); t += r * .62 / h
    for x, y, h in ((-.118, -.020, .040), (-.117, .006, .030), (-.116, .030, .046), (.020, .116, .042), (-.012, .117, .030), (.046, -.116, .036), (.014, -.117, .026)):
        for q in range(5): run(x + g.normal() * .005 * (q > 0), y + g.normal() * .005 * (q > 0), -.004, h * (1 if q == 0 else g.uniform(.3, .7)), .0082 if q == 0 else .006)
    S_ = np.array(S_); inst(p, [lambda q: lumpball(q, (0, 0, 0), 1, 'CastleSand', 20, .10), lambda q: lumpball(q, (0, 0, 0), (1.08, .92, 1), 'CastleSand', 20, .16)], P_, g.integers(0, 2, len(P_)), S_, qz(g.uniform(0, 6.28, len(P_)))); print('[castle] drips', len(P_), flush=True)
def rubble(p, seed=9):   # what fell off: sand crumbs round every foot and a few square bits of broken merlon
    g = np.random.default_rng(seed); P_, S_ = [], []
    for x, y, R in ((-.085, -.080, .030), (-.085, .080, .030), (.085, -.080, .027), (.085, .080, .027)):
        q = g.uniform(0, 6.28, 220); d = R * 1.07 + g.exponential(.007, 220); P_ += list(np.c_[x + d * np.cos(q), y + d * np.sin(q), np.full(220, .0015)])
    for a, b in (((-.085, -.080), (-.085, .080)), ((-.085, -.080), (.085, -.080)), ((-.085, .080), (.085, .080)), ((.085, -.080), (.085, .080))):
        a, b = np.array(a), np.array(b); o = np.array((np.sign(a[0]) if a[0] == b[0] else 0, np.sign(a[1]) if a[1] == b[1] else 0)); t = g.random(260); d = .0125 + g.exponential(.006, 260); P_ += list(np.c_[(a + (b - a) * t[:, None] + o * d[:, None]), np.full(260, .0015)])
    P_ = np.array(P_); m = len(P_); r_ = .00045 + .0014 * g.random(m) ** 3; P_[:, 2] = .0012 + r_ * .4; inst(p + '/crumbs', [lambda q: lumpball(q, (0, 0, 0), (1, .85, .7), 'CastleSand', 12, .2)], P_, np.zeros(m), r_, rq(m, g))
    for k, (x, y, rz) in enumerate(((.112, -.052, 30), (-.112, .064, 75), (.040, -.108, 12), (-.050, .106, 50), (.118, .046, 64))): xf(p + '/bit%d' % k, trs((x, y, .0030), rz, 1, g.uniform(-25, 25), g.uniform(-30, 30))); rbox(p + '/bit%d/m' % k, (0, 0, 0), (.0070, .0055, .0050), 'CastleSand', .0006)
def wall(p, L, w, h, seed):   # a straight wall cut flat with a trowel: sharp top edge, two layer lines, fine grain only
    r = np.random.default_rng(seed + 30); n, k = 160, 120; s = np.linspace(-L / 2, L / 2, n); q = r.normal(size=(n, k)); f = np.fft.fft2(q); kk = np.hypot(*np.meshgrid(np.fft.fftfreq(k) * k, np.fft.fftfreq(n) * n)); q = np.real(np.fft.ifft2(f * np.exp(-(kk / 40) ** 2))); q /= q.std()
    C = [(w * .56, -.012), (w * .53, 0.)]
    for z in (h * .34, h * .67): C += [(w * .53 - .0004 * z / h, z - .0013), (w * .53 - .0014, z - .0004), (w * .53 - .0014, z + .0004), (w * .53 - .0004 * z / h, z + .0013)]
    C += [(w * .50, h * .94), (-w * .50, h * .94)]
    for z in (h * .67, h * .34): C += [(-w * .53 + .0004 * z / h, z + .0013), (-w * .53 + .0014, z + .0004), (-w * .53 + .0014, z - .0004), (-w * .53 + .0004 * z / h, z - .0013)]
    C += [(-w * .53, 0.), (-w * .56, -.012)]; C = np.array(bev(C, .0007)); l = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]; t = np.linspace(0, l[-1], k); Y, Z = np.interp(t, l, C[:, 0]), np.interp(t, l, C[:, 1]); P = np.dstack([np.repeat(s[:, None], k, 1), Y[None] + .00015 * q * np.sign(Y)[None], Z[None] + .00010 * q]); grid(p, P, 'CastleSand')
def shell(p, M, kind=0):   # 0 scallop, 1 clam, 2 spiral
    xf(p, M); m = ('ShellP', 'ShellW', 'ShellB')[kind]
    if kind == 2:
        t = np.linspace(0, 1, 120); a = t * 2 * math.pi * 4.5; r = .0155 * (1 - t) ** 1.1 + .0004; tube(p + '/m', np.c_[r * .75 * np.cos(a), .038 * t - .012, r * .75 * np.sin(a) + .009], r * .80 + .0005, m, 18); return
    n, k = 22, 91; u, v = np.meshgrid(np.linspace(-1.12, 1.12, k), np.linspace(.04, 1, n)); rb = 1 + (.045 * np.cos(u * 34) if kind == 0 else .008 * np.sin(v * 50)); R = .024 * v * (1 + .05 * np.cos(u * 34) * (kind == 0) * v); Z = .0105 * np.sin(np.clip(v * 1.05, 0, 1) * math.pi * .56 + .35) * np.cos(u * .95) * rb; slab(p + '/m', np.dstack([R * np.sin(u), R * np.cos(u) - .010, Z])[:, ::-1], .0010, m)
    if kind == 0: rbox(p + '/e', (0, -.0095, .0035), (.017, .006, .003), m, .0012)
def starfish(p, M, R=.034):
    xf(p, M); n, k = 24, 151; u, v = np.meshgrid(np.linspace(0, 2 * math.pi, k), np.linspace(.01, 1, n)); A = np.abs(((u * 5 / 2 / math.pi + .5) % 1) - .5) * 2; r = R * (.30 + .70 * (1 - A) ** 2.0); bend = .20 * np.sin(u * 2 + 1); Z = .0088 * np.sqrt(np.clip(1 - v ** 2, 0, 1)) * (.55 + .45 * (1 - A)); grid(p + '/m', np.dstack([r * v * np.cos(u + bend * v ** 2), r * v * np.sin(u + bend * v ** 2), Z]), 'Star'); g = np.random.default_rng(3); q = [(R * t * .92 * math.cos(a), R * t * .92 * math.sin(a), .0088 * math.sqrt(1 - t * t * .9) * .92) for a0 in range(5) for t in np.linspace(.08, .82, 9) for a in (a0 * 2 * math.pi / 5 + .20 * math.sin(a0 * 4 * math.pi / 5 + 1) * t * t,)]; inst(p + '/d', [lambda z: sph(z, (0, 0, 0), 1, 'ShellW', 12)], q, np.zeros(len(q)), g.uniform(.0007, .0013, len(q)))
def frond(p, M, L=.95, seed=0, dry=False):
    r = np.random.default_rng(seed); xf(p, M); t = np.linspace(0, 1, 40); droop = r.uniform(.75, 1.15) * (1.5 if dry else 1); a = .62 - 1.75 * droop * t ** 1.35; ds = L / 39; C = np.c_[np.r_[0, np.cumsum(np.cos(a[:-1]) * ds)], .05 * L * np.sin(t * 2 + seed) * t, np.r_[0, np.cumsum(np.sin(a[:-1]) * ds)]]; m = 'LeafDry' if dry else 'Leaf'; tube(p + '/r', C, .0085 * (1 - t) ** .8 + .0014, 'LeafDry', 10); V, Fc, UV = [], [], []; n = 62
    for s in (-1, 1):
        for i in range(n):
            q = .10 + .89 * (i + .5 * (s > 0)) / n; c = np.array([np.interp(q, t, C[:, k]) for k in range(3)]); an = np.interp(q, t, a); T = np.array((math.cos(an), 0, math.sin(an))); U = np.array((-math.sin(an), 0, math.cos(an))); l = L * .34 * math.sin(math.pi * min(1, .16 + .86 * q)) ** .75 * r.uniform(.82, 1.08); d = np.array((0, s, 0)) * .80 + T * (.42 + .40 * q) + U * (.16 if not dry else -.3); d /= np.linalg.norm(d); w = .0125 * r.uniform(.8, 1.1); W_ = np.cross(d, U); W_ /= np.linalg.norm(W_); b = len(V); h = np.linspace(0, 1, 7); g = r.uniform(.5, 1.0)
            for j, e in enumerate(h): k = c + d * l * e + np.array((0, 0, -1.)) * l * g * .55 * e ** 2.1; ww = w * (math.sin(math.pi * min(1, .12 + .88 * e)) ** .6 if e < 1 else .02); V += [k - W_ * ww / 2 + U * .0022 * (e < 1), k, k + W_ * ww / 2 + U * .0022 * (e < 1)]; UV += [(0, e), (.5, e), (1, e)]
            for j in range(6): Fc += [(b + j * 3, b + j * 3 + 1, b + j * 3 + 4, b + j * 3 + 3), (b + j * 3 + 1, b + j * 3 + 2, b + j * 3 + 5, b + j * 3 + 4)]
    V = np.array(V); Fc = np.array(Fc); g = mesh(p + '/l', V, Fc, m, normals(V, Fc), np.array(UV)); g.CreateDoubleSidedAttr(True)
def palm(p, M, H=2.1, lean=.55, seed=0, n=15, proto=None):
    r = np.random.default_rng(seed + 70); xf(p, M); t = np.linspace(0, 1, 260); C = np.c_[lean * t ** 1.7, .06 * np.sin(t * 3 + seed), H * t * (1 - .06 * t)]; rr = (.070 - .032 * t + .045 * np.exp(-t / .05)) * (1 + .055 * (1 - (t * 34 % 1)) ** 2 - .02); tube(p + '/t', C, rr, 'Bark', 40, uvl=(2, 5)); top = C[-1]; N = 130; a = r.uniform(0, 6.28, N); u = r.random(N); strands(p + '/husk', top + np.c_[.030 * np.cos(a), .030 * np.sin(a), -.14 + .16 * u], np.c_[np.cos(a) * .5, np.sin(a) * .5, r.uniform(-.2, 1, N)], r.uniform(.04, .10, N), 'Rope', .0022, .4)
    for k in range(n): a = k * 137.5; el = -8 + 62 * (k / n) ** 1.2; xf(p + '/f%d' % k, Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0, 1, 0), -el + 30)) * trs((top[0], top[1], top[2] + .02 + .03 * k / n), a)); g = UsdGeom.Xform.Define(S_(), p + '/f%d/g' % k); g.GetPrim().GetReferences().AddInternalReference('/World/Fronds/f%d' % (k % 5 if k > 2 else 5)); g.GetPrim().SetInstanceable(True)
    for k in range(6): a = k * 1.05 + seed; lumpball(p + '/n%d' % k, (top[0] + .075 * math.cos(a), top[1] + .075 * math.sin(a), top[2] - .045 - .02 * (k % 2)), (.044, .044, .052), 'Nut', 28, .03)
def S_(): return K.S
def guard_tower(p, M):   # faces +x
    xf(p, M); w, d, h0, h1 = .30, .30, .44, .34
    for i, sx in enumerate((-1, 1)):
        for j, sy in enumerate((-1, 1)): beam(p + '/leg%d%d' % (i, j), (sx * (d / 2 + .060), sy * (w / 2 + .050), -.10), (sx * (d / 2 - .014), sy * (w / 2 - .014), h0 + h1), .026, .026, 'PaintWhite', .003)
    for j, sy in enumerate((-1, 1)): beam(p + '/x%d' % j, (-.19, sy * (w / 2 + .035), .06), (.17, sy * (w / 2 + .010), .37), .018, .008, 'PaintWhite'); beam(p + '/y%d' % j, (.19, sy * (w / 2 + .037), .06), (-.17, sy * (w / 2 + .012), .37), .018, .008, 'PaintWhite')
    for k in range(11): rbox(p + '/fl%d' % k, (-.20 + k * .0415, 0, h0), (.038, w + .08, .012), 'Wood', .002)
    for k in range(10):   # weatherboards: back and sides, with an open front
        z = h0 + .022 + k * .031; hh = .0335
        for q, (a, b) in enumerate((((-d / 2, -w / 2), (-d / 2, w / 2)), ((-d / 2, -w / 2), (.07, -w / 2)), ((-d / 2, w / 2), (.07, w / 2)))):
            if q and 3 <= k <= 6: a2 = (-.085, a[1]); beam(p + '/s%d_%da' % (k, q), (*a, z), (*a2, z), .006, hh, 'PaintRed', .0015); beam(p + '/s%d_%db' % (k, q), (.02, a[1], z), (*b, z), .006, hh, 'PaintRed', .0015)
            else: beam(p + '/s%d_%d' % (k, q), (*a, z), (*b, z), .006, hh, 'PaintRed', .0015)
    for s in (-1, 1):
        for q, (x, z, l, v) in enumerate(((-.0325, h0 + .105, .120, 0), (-.0325, h0 + .235, .120, 0), (-.088, h0 + .17, .135, 1), (.023, h0 + .17, .135, 1))): rbox(p + '/wf%d%d' % (s + 1, q), (x, s * (w / 2 + .003), z), (.012 if v else l, .012, l if v else .012), 'PaintWhite', .0025)
        u = np.linspace(0, 1, 2)
        for k in range(8): x = -.235 + .062 * k; y0, y1 = 0, s * (w / 2 + .085); z1 = h0 + h1 - .015; z0 = h0 + h1 + .085; beam(p + '/rf%d%d' % (s + 1, k), (x, y0, z0), (x, y1, z1), .060, .010, 'PaintWhite' if k % 2 else 'PaintTeal', .002)
    beam(p + '/ridge', (-.275, 0, h0 + h1 + .094), (.225, 0, h0 + h1 + .094), .022, .012, 'PaintWhite')
    for j, sy in enumerate((-1, 1)):
        beam(p + '/rp%d' % j, (.205, sy * (w / 2 + .025), h0), (.205, sy * (w / 2 + .025), h0 + .125), .013, .013, 'PaintWhite'); beam(p + '/rs%d' % j, (.205, sy * (w / 2 + .025), h0 + .12), (.06, sy * (w / 2 + .025), h0 + .12), .013, .010, 'PaintWhite'); beam(p + '/lad%d' % j, (.40, sy * .075, -.04), (.215, sy * .075, h0 + .125), .018, .011, 'PaintWhite')
    for k in range(6): t = (k + .9) / 7.4; rbox(p + '/st%d' % k, (.40 - .185 * t * 1.18, 0, -.04 + (h0 + .165) * t * 1.0), (.034, .150, .009), 'Wood', .002)
    quad(p + '/sign', [(.158, -.135, h0 + h1 - .052), (.158, .135, h0 + h1 - .052), (.158, .135, h0 + h1 + .010), (.158, -.135, h0 + h1 + .010)], 'Sign_guard'); rbox(p + '/signb', (.151, 0, h0 + h1 - .021), (.012, .280, .072), 'PaintWhite', .003)
    xf(p + '/buoy', trs((.092, w / 2 + .020, h0 + .200), 0, 1, 0, 90)); ring(p + '/buoy/r', (0, 0, 0), .046, .0135, ('VinylRed', 'VinylWhite'), 96, 24, col=lambda u, v: ((u * 4) % 1 < .30).astype(int)); ring(p + '/buoy/c', (0, 0, 0), .0625, .0016, 'Rope', 72, 8)
    tube(p + '/mast', [(-.12, 0, h0 + h1 + .06), (-.12, 0, h0 + h1 + .40)], .0052, 'PaintWhite', 18); u, v = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 18)); ws = pennant(.155, .098, 0., 2., False, 40, 18) * (1, 1, 1); ws[..., 2] = -v * .098 - .155 * (.10 * u ** 2) + h0 + h1 + .39; ws = np.dstack([-.12 + ws[..., 0] * math.cos(-1.6) - ws[..., 1] * math.sin(-1.6), ws[..., 0] * math.sin(-1.6) + ws[..., 1] * math.cos(-1.6), ws[..., 2]])
    slab(p + '/flag', ws[:, :], .0010, 'ClothRed'); sph(p + '/mk', (-.12, 0, h0 + h1 + .405), .010, 'PlasticYellow', 24)
def sign(p, M): xf(p, M); beam(p + '/p', (0, 0, -.1), (0, 0, .30), .016, .016, 'PaintWhite'); rbox(p + '/b', (.012, 0, .235), (.010, .150, .166), 'PaintNavy', .003); quad(p + '/q', [(.0174, -.070, .157), (.0174, .070, .157), (.0174, .070, .313), (.0174, -.070, .313)], 'Sign_rules')
def driftwood(p, M, L=.60, seed=1):
    xf(p, M); r = np.random.default_rng(seed)
    def limb(q, a, d, L, R, n=90, taper=.75): t = np.linspace(0, 1, n); ph = r.uniform(0, 6, 4); s = np.cross(d, (0, 0, 1.)); C = np.array(a) + np.outer(t * L, d) + np.outer(.06 * L * np.sin(t * 5 + ph[0]), s) + np.outer(.03 * L * np.sin(t * 7 + ph[1]), (0, 0, 1)); tube(q, C, R * (1 - taper * t) * (1 + .09 * np.sin(t * 21 + ph[2]) + .05 * np.sin(t * 47 + ph[3])), 'Drift', 30, uvl=(2, 2)); return C
    C = limb(p + '/a', (-L / 2, 0, .016), np.array((1, 0, .04)), L, .028); limb(p + '/b', C[34], np.array((.6, .6, .50)) / .98, L * .42, .015, 60); limb(p + '/c', C[58], np.array((.55, -.66, .40)) / .95, L * .30, .011, 50); limb(p + '/d', C[16], np.array((-.1, -.7, .55)) / .9, L * .20, .010, 40)
def grass(p, H, pts, seed=0):
    r = np.random.default_rng(seed); P0, D, L, K_ = [], [], [], []
    for x, y, n, h in pts: a = r.uniform(0, 6.28, n); q = np.abs(r.normal(size=n)) * .030; X, Y = x + q * np.cos(a), y + q * np.sin(a); P0.append(np.c_[X, Y, H(X, Y) - .005]); s = r.uniform(.06, .50, n); D.append(np.c_[np.cos(a) * s + .22, np.sin(a) * s - .10, np.ones(n)]); L.append(h * r.uniform(.55, 1.15, n)); K_.append(r.random(n) < .30)
    P0, D, L, K_ = map(np.concatenate, (P0, D, L, K_)); strands(p + 'g', P0[~K_], D[~K_], L[~K_], 'Grass', .0030, .55); strands(p + 'd', P0[K_], D[K_], L[K_], 'GrassD', .0028, .75)
def flower(p, M, m='Petal'):
    xf(p, M)
    for k in range(5): u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 10)); w = .0062 * np.sin(math.pi * np.clip(.10 + .80 * v, 0, 1)) ** .8; xf(p + '/p%d' % k, trs((0, 0, 0), k * 72)); slab(p + '/p%d/m' % k, np.dstack([.0012 + .0125 * v, u * w, .0035 * v - .0045 * v ** 3 + .0016 * u * u]), .0005, m)
    sph(p + '/c', (0, 0, .0016), .0024, 'PlasticYellow', 18)