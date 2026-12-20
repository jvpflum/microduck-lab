"""Things the ducks wear. Every item is fitted to the robot's own surface: its head and body triangles are read from the model,
and the item is laid on them with a small gap. Coordinates are those of the standing robot (metres, x forward, z up, trunk at the origin)."""
import math, numpy as np
import kit as K
from kit import *
from props import flower
T = {}
HEADP = ('top_head_shell', 'bottom_head_shell', 'jaw', 'jaw_soft', 'face_part', 'lens', 'noenoeil', 'm12_lens_holder', 'soft_mouth_top'); BODYP = ('left_shell', 'right_shell', 'np_f970', 'power_support', 'trunk_base')
def learn(path):
    """read the triangles of a duck that stands at rest"""
    c = UsdGeom.XformCache(); base = c.GetLocalToWorldTransform(K.S.GetPrimAtPath(path + '/R/Geometry/trunk_base')).GetInverse(); o = {}
    for p in Usd.PrimRange(K.S.GetPrimAtPath(path)):
        if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() != 'guide':
            m = UsdGeom.Mesh(p); v = np.array(m.GetPointsAttr().Get()); w = (np.c_[v, np.ones(len(v))] @ np.array(c.GetLocalToWorldTransform(p) * base))[:, :3]; o.setdefault(p.GetName(), []).append(w[np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)])
    T['head'] = np.concatenate([np.concatenate(o[n]) for n in HEADP]); T['body'] = np.concatenate([np.concatenate(o[n]) for n in BODYP]); T['shell'] = np.concatenate(o['top_head_shell'] + o['bottom_head_shell'] + o['jaw'])
def hit(tri, o, d):
    """distance along the ray to the first triangle, or nan"""
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]; h = np.cross(d, e2); q = (e1 * h).sum(1); ok = np.abs(q) > 1e-14; f = 1 / np.where(ok, q, 1); s = o - a; u = f * (s * h).sum(1); g = np.cross(s, e1); v = f * (g @ d); t = f * (e2 * g).sum(1); m = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0); return t[m].min() if m.any() else np.nan
def side(x, z, s, gap, tri='shell'):
    """the outside of the head at (x, z), on side s = +-1, moved out by gap"""
    for dz in (0, .002, -.002, .004, -.004, .007, -.007):
        t = hit(T[tri], np.array((x, s * .2, z + dz)), np.array((0, -s, 0.)))
        if t == t and .2 - t > .004: return s * (.2 - t + gap)
    return s * gap
def soft(C, n=5):   # take small steps out of a path, ends stay
    C = np.asarray(C, float).copy()
    for _ in range(n): C[1:-1] = .5 * C[1:-1] + .25 * (C[:-2] + C[2:])
    return C
def fit_crown(front, tilt, prof, gap=.0016, n=2.5):
    """Where a hat sits. The opening lies in a plane through (front) that drops towards the back by tilt degrees. Returns the placement
    and the two half-axes of a rounded opening that just holds every part of the head above that plane, under a crown of profile prof(h) -> share of the width."""
    a = math.radians(tilt); ex = np.array((math.cos(a), 0, math.sin(a))); ez = np.array((-math.sin(a), 0, math.cos(a))); P = T['head'].reshape(-1, 3); o = np.array((front[0], 0, front[1])); q = P - o; h = q @ ez; k = h > -.0015; u, v, h = (q @ ex)[k], q[k, 1], np.maximum(h[k], 0); c = (u.max() + u.min()) / 2; A = (u.max() - u.min()) / 2 * .90; B = np.abs(v).max() * .90
    for _ in range(400):
        m = (np.abs((u - c) / (A * prof(h))) ** n + np.abs(v / (B * prof(h))) ** n) ** (1 / n); i = m.argmax()
        if m[i] <= 1: break
        ku, kv = abs((u[i] - c) / A) ** n, abs(v[i] / B) ** n; A *= 1 + .01 * ku / (ku + kv); B *= 1 + .01 * kv / (ku + kv)
    A += gap; B += gap; O = o + ex * c; M = np.eye(4); M[0, :3], M[1, :3], M[2, :3], M[3, :3] = ex, (0, 1, 0), ez, O; print('[wear] crown %.1f x %.1f mm, head reaches %.1f mm into it' % (A * 2e3, B * 2e3, h.max() * 1e3), flush=True); return Gf.Matrix4d(*M.ravel().tolist()), A, B
def oval(a, A, B, n=2.5): c, s = np.cos(a), np.sin(a); r = (np.abs(c) ** n + np.abs(s) ** n) ** (-1 / n); return A * r * c, B * r * s
def dome(H, sq=2.6): return lambda h: np.clip(1 - np.clip(np.asarray(h) / H, 0, .999) ** sq, 1e-3, 1) ** (1 / sq)
def sunhat(p, band='ClothCoral', tilt=14, front=.1580, brim=.040, H=.044, seed=8):
    f = dome(H, 2.9); M, A, B = fit_crown((.0915, front), tilt, f); xf(p, M); a = np.arange(145) * 2 * math.pi / 144; X, Y = oval(a, A, B); N = np.c_[X / A ** 2, Y / B ** 2]; N /= np.linalg.norm(N, axis=1)[:, None]
    h = H * np.r_[np.sin(np.linspace(math.pi / 2, 0, 34)) ** 1.0]; R = []
    for z in h: k = f(z) if z < H * .998 else 1e-3; R.append(np.c_[X * k, Y * k, np.full(len(a), z - .004 * math.exp(-(k / .45) ** 2))])
    g = np.random.default_rng(seed); s = np.linspace(0, 1, 26)[1:]
    for t in s: w = .0055 * np.sin(2 * a + .9) + .003 * np.sin(3 * a + 2) + .0012 * np.sin(7 * a); R.append(np.c_[X + N[:, 0] * brim * t, Y + N[:, 1] * brim * t, -.0007 - .0015 * np.sin(math.pi * t) + t ** 1.6 * (w + .002) - .0075 * t ** 1.5 * np.abs(np.sin(a)) ** 2])
    R = np.stack(R); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, 36], axis=0), axis=1))]; uv = np.dstack(np.broadcast_arrays(a[None] / (2 * math.pi) * 9, L[:, None] * 22)); slab(p + '/h', R[:, ::-1], .0018, 'StrawUV', uv[:, ::-1]); E = R[-1]; tube(p + '/edge', np.r_[E, E[1:2]], .0014, 'StrawUV', 10, cap=False, uvl=(1, 60))
    z = np.linspace(.0016, .0125, 7); P = np.stack([np.c_[X * (f(q) + .0016 / B), Y * (f(q) + .0016 / B), np.full(len(a), q)] for q in z]); slab(p + '/band', P, .0010, band); q = np.argmin(np.abs(a - math.radians(62))); flower(p + '/fl', frame((X[q] + N[q, 0] * .0022, Y[q] + N[q, 1] * .0022, .0075), (0, 0, 1), (*N[q], .1)), 'Petal'); flower(p + '/fl2', trs((0, 0, 0), 0, .72) * frame((X[q + 5] + N[q + 5, 0] * .0022, Y[q + 5] + N[q + 5, 1] * .0022, .0050), (0, .3, 1), (*N[q + 5], .1)), 'PetalY')
    n = 170; j = g.integers(0, 144, n); strands(p + '/fr', E[j], np.c_[N[j] + g.normal(size=(n, 2)) * .5, g.normal(size=n) * .25], g.uniform(.002, .0055, n), 'Rope', .00045)
def cap(p, m='ClothTeal', m2='ClothWhite', tilt=10.5, front=.1560, H=.029):
    f = dome(H, 3.4); M, A, B = fit_crown((.0925, front), tilt, f, .0014, 3.); xf(p, M); a = np.arange(145) * 2 * math.pi / 144; X, Y = oval(a, A, B, 3.); k6 = 1 - .010 * np.abs(np.cos(3 * a)) ** 10; R = np.stack([np.c_[X * k6 * k, Y * k6 * k, np.full(len(a), z)] for z, k in [(H * math.sin(t), f(H * math.sin(t)) if t < 1.5 else max(1e-3, math.cos(t))) for t in np.linspace(math.pi / 2, 0, 40)]]); slab(p + '/crown', R[:, ::-1], .0014, m); sph(p + '/button', (0, 0, H + .0005), (.0040, .0040, .0024), m2, 24); tube(p + '/hem', np.c_[X * 1.012, Y * 1.012, 0 * X + .0008], .0011, m2, 10, cap=False)
    for q in range(6): b = int(round((q * 60 + 30) / 2.5)); tube(p + '/seam%d' % q, R[:, b] * (1.012, 1.012, 1) + (0, 0, .0005), .00055, m2, 8)
    b = np.linspace(-1.02, 1.02, 61); x, y = oval(b, A * 1.006, B * 1.006, 3.); s = np.linspace(0, 1, 18)[:, None]; L = .036 * np.cos(b / 1.02 * math.pi / 2)[None] ** .6; bow = -.0075 * (np.abs(y) / B) ** 2; E = np.dstack([x + s * L, y * (1 + .05 * s), .0008 - .010 * s ** 1.3 * (L / .036) + bow * s ** .7]); slab(p + '/bill', E[:, ::-1], .0022, m2); tube(p + '/edge', E[-1], .0014, m, 10)
    for q in (.25, .5, .75): i = int(q * 17); tube(p + '/st%d' % i, E[i] + (0, 0, .0012), .00035, m, 6)
def shades(p, frame_='PlasticCoral', lens='Lens', Z=.1335):
    """sunglasses: the lenses stand 2 mm off the camera, the rims rest on the front edge of the shell, the arms lie along its sides"""
    xf(p); X = .0937; ry, rz, cy = .0172, .0127, .0203; bend = lambda y: X - .9 * np.asarray(y) ** 2; b = np.linspace(0, 2 * math.pi, 73)[:-1]
    for s in (-1, 1):
        e = lambda k: (s * cy + k * ry * np.sign(np.cos(b)) * np.abs(np.cos(b)) ** .74, Z + k * rz * np.sign(np.sin(b)) * np.abs(np.sin(b)) ** .74 + .0015 * k * s * np.cos(b)); Y, z = e(1.); C = np.c_[bend(Y), Y, z]; tube(p + '/f%d' % (s + 1), np.r_[C, C[:2]], .0019, frame_, 14, cap=False); R = []
        for k in np.linspace(.01, .985, 12): y, z = e(k); R.append(np.c_[bend(y) + .0016 * (1 - k * k), y, z])
        grid(p + '/l%d' % (s + 1), np.stack(R), lens, closed=True)
        xs = np.linspace(.084, .012, 16); zs = Z + .0040 - .0012 * np.linspace(0, 1, 16); arm = np.c_[xs, [side(x, z, s, .0016) for x, z in zip(xs, zs)], zs]; arm = soft(arm, 6); arm[:, 1] = [s * max(s * y, s * side(x, z, s, .0012)) for (x, y, z) in arm]; tail = [(x, side(x, z, s, .0014), z) for x, z in ((.007, Z - .000), (.003, Z - .004), (.001, Z - .009))]
        hinge = np.array(((bend(s * (cy + ry)), s * (cy + ry + .0008), Z + .0040), (.0905, arm[0, 1] + s * .0012, Z + .0040))); tube(p + '/t%d' % (s + 1), soft(np.r_[hinge, arm, tail], 1), np.r_[.0018, .0017, np.full(16, .00135), .0015, .0015, .0015], frame_, 12); rbox(p + '/h%d' % (s + 1), hinge[0] + (-.0010, 0, 0), (.0030, .0030, .0046), frame_, .0008)
    y = np.linspace(-.0042, .0042, 11); tube(p + '/br', np.c_[bend(y) + .0003, y, Z + .0040 + .0018 * np.cos(y / .0042 * 1.5)], .0016, frame_, 12)
def mask(p, frame_='PlasticYellow', Z=.1325):
    """dive mask on the front edge of the shell, strap round the head, snorkel clipped to the strap on the left"""
    xf(p); b = np.linspace(0, 2 * math.pi, 97)[:-1]; Y = .0392 * np.sign(np.cos(b)) * np.abs(np.cos(b)) ** .55; z = Z + (.0175 - .0035 * (np.abs(Y) / .039) ** 3 * (np.sin(b) > 0)) * np.sign(np.sin(b)) * np.abs(np.sin(b)) ** .6; X = .0948 - .8 * Y ** 2; C = np.c_[X, Y, z]; tube(p + '/f', np.r_[C, C[:2]], .0030, frame_, 16, cap=False); S0 = C - (.0008, 0, 0); S1 = np.c_[np.full(96, .0875), Y * .975, Z + (z - Z) * .95]; grid(p + '/s', np.stack([S0, .5 * (S0 + S1) + np.c_[0 * Y, Y * .02, (z - Z) * .03], S1]), 'Rubber', closed=True, flip=True); grid(p + '/l', np.stack([np.c_[.0952 - .8 * (k * Y) ** 2, k * Y, Z + k * (z - Z)] for k in np.linspace(.01, .97, 9)]), 'Glass', closed=True)
    zl = lambda x: Z + .003 + (x - .09) * .075; W = []   # the strap: level with the mask, falling a little to the back
    for x in np.linspace(.086, -.006, 22): W.append((x, side(x, zl(x), 1, .0013), zl(x)))
    for q in np.linspace(.9, 0, 8)[1:]: x0 = -.006; d = np.array((-math.cos(q), math.sin(q), 0.)); t = hit(T['shell'], np.array((.010, 0, zl(-.02))) + d * .2, -d); W.append(tuple(np.array((.010, 0, zl(-.02))) + d * (.2 - t + .0013)))
    W = soft(W, 4); W = np.r_[W, W[-2::-1] * (1, -1, 1)]; up = np.array((0, 0, 1.)); hw = np.interp(np.abs(np.linspace(-1, 1, len(W))), (0, .8, 1), (.0046, .0038, .0034)); slab(p + '/strap', np.stack([W + up * hw[:, None] * t for t in np.linspace(-1, 1, 7)], 1), .0014, 'Rubber')
    for s in (-1, 1): y = side(.084, zl(.084), s, .0022); rbox(p + '/bk%d' % (s + 1), (.0845, y, zl(.084)), (.0075, .0036, .0105), frame_, .0014)
    r = .0046; x = .066; y1 = side(x, zl(x), 1, .0030 + r); C = soft([(.0905, .012, .1015), (.0915, .022, .1000), (.0880, .036, .0995), (.0800, .0475, .1020), (.0730, y1 + .0035, .1090), (.0690, y1 + .0018, .1200), (x, y1, zl(x)), (.062, y1 + .0005, .158), (.057, y1 + .001, .182), (.051, y1 + .0005, .206), (.046, y1 - .0015, .222)], 1); t = np.linspace(0, 1, len(C)); from scipy.interpolate import CubicSpline
    C = CubicSpline(t, C)(np.linspace(0, 1, 70)); tube(p + '/t', C, r, frame_, 20, cap=False); tube(p + '/tt', C[-9:], r + .0006, 'PlasticRed', 20, cap=False); tube(p + '/ti', C[-2:] - (0, 0, .0004), r * .8, 'Black', 16); sph(p + '/mp', C[0], (.0040, .0075, .0042), 'Rubber', 20); ring(p + '/clip', (x, y1, zl(x)), r + .0010, .0013, 'Rubber', 40, 10)
def lei(p, seed=0, lie=0.):
    """a flower garland that lies on the shoulders round the neck and hangs over the chest"""
    xf(p); g = np.random.default_rng(seed); b = np.linspace(0, 2 * math.pi, 181)[:-1]; x = .013 + .0300 * np.cos(b); y = .0285 * np.sin(b) * (1 - .18 * np.cos(b)); fr = np.clip((x - .013) / .0300, 0, 1); top = np.array([.3 - hit(T['body'], np.array((q, w, .3)), np.array((0, 0, -1.))) for q, w in zip(x, y)]); top = np.where(np.isfinite(top), top, .0385); z = np.where(fr > 0, np.minimum(top, .0385) - .021 * fr ** 2.0, top) + .0052; x = x + .0020 * fr; 
    if lie:   # a duck that leans back: the front half slides down and lies on the chest
        z = z - lie * fr ** 1.2; f = np.array([.3 - hit(T['body'], np.array((.3, w, min(h, .030))), np.array((-1., 0, 0))) for w, h in zip(y, z)]); f = np.where(np.isfinite(f), f, x) + .0052; x = np.where(fr > .30, np.minimum(x, f), x)
    C = np.c_[x, y, z]
    for _ in range(25): C = .5 * C + .25 * (np.roll(C, 1, 0) + np.roll(C, -1, 0))
    tube(p + '/s', np.r_[C, C[:2]], .0011, 'Leaf', 8, cap=False); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[C, C[:1]], axis=0), axis=1))]; n = 30; mid = C.mean(0) - (0, 0, .03)
    for k in range(n): q = [np.interp((k + .5) / n * L[-1], L, np.r_[C[:, i], C[:1, i]]) for i in range(3)]; o = np.array(q) - mid; o[2] = abs(o[2]) * (.9 + .5 * (k % 2)); o += g.normal(size=3) * .010; flower(p + '/f%d' % k, trs((0, 0, 0), g.uniform(0, 72), g.uniform(.60, .74)) * frame(np.array(q) + g.normal(size=3) * .0008, (.3, 1, .2), o), ('Petal', 'PetalY', 'PetalW')[k % 3])
def ring_(p, cols, R=.0865, t=.0300, z=.0320, turn=15, tilt=0):
    """a swim ring round the body, resting on the hips. The hole clears the trunk, the tube stays above the legs"""
    import props; props.swimring(p, trs((-.006, 0, z), turn, 1, tilt), R, t, cols)
def points(path, M, names=None, exact=False):
    """every vertex of a duck in the frame M"""
    c = UsdGeom.XformCache(); B = M.GetInverse(); o = []
    for p in Usd.PrimRange(K.S.GetPrimAtPath(path)):
        if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputePurpose() != 'guide' and (names is None or (p.GetName() in names if exact else any(n in str(p.GetPath()) for n in names))): v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get()); o.append((np.c_[v, np.ones(len(v))] @ np.array(c.GetLocalToWorldTransform(p) * B))[:, :3])
    return np.concatenate(o)
def lounger(chair, path, M, color='teal', look=.35, back=38, at=(.057, .0882), thigh=76, calf=34, toes=36):
    """A duck that sits in a deck chair: back against the cloth, weight in the seat, legs over the front rail, heels on the sand.
    Angles in degrees; thigh and calf are measured from straight down towards the front."""
    r = math.radians; D = trs((at[0], 0, at[1]), 0, 1, -back) * M; h = r(thigh - back) - math.atan2(V1[0], -V1[1]); k = r(calf - back) - h; q = dict(head(-.50, -.04, look, .05)); e = r(toes - back) - h - k
    for s, d in (('left', 1), ('right', -1)): q.update({s + '_hip_pitch': h + .03 * d, s + '_knee': k, s + '_ankle': e, s + '_hip_yaw': .10 * d, s + '_hip_roll': 0})
    xf(path); fx = duck(path, D, q, color); P = points(path, M); low = P[P[:, 0] > .125][:, 2].min(); print('[chair] heels %.1f mm above the sand' % (low * 1e3), flush=True); import props; props.chair(chair, M, load=P[(P[:, 0] < props.CHAIR_B[0] + .004) & (np.abs(P[:, 1]) < .080)]); B = props.CHAIR_B; d = np.hypot(P[:, 0] - B[0], P[:, 2] - B[1]).min(); print('[chair] legs clear the rail by %.1f mm' % ((d - .0064) * 1e3), flush=True)
    sunhat(fx('head_roll', 'sunhat'), tilt=13, brim=.034); shades(fx('head_roll', 'shades')); lei(fx(None, 'lei'), lie=.016); return fx
