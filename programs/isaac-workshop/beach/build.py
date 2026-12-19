"""Builds the beach.  python build.py set      the sand, props and ducks on land -> set.usdc, land.npz
                     python build.py water sim=sim\\hi f=77   the sea at one moment, wet sand, the ducks in the water -> water.usdc
                     Both are joined by scene.usda."""
import sys, os, math, json
import numpy as np
import kit as K, props as P, shore, sea
from kit import *
from scipy.ndimage import gaussian_filter, map_coordinates
a = dict(q.split('=', 1) if '=' in q else (q, 1) for q in sys.argv[1:]); R = ROOT + os.sep; LIFT = 8.   # the renderer tints what lies below z = 0, so lift everything
SUN_AZ, SUN_EL = math.radians(float(os.environ.get('SUN_AZ', 148))), math.radians(float(os.environ.get('SUN_EL', 12))); SUN = np.array((math.cos(SUN_EL) * math.cos(SUN_AZ), math.cos(SUN_EL) * math.sin(SUN_AZ), math.sin(SUN_EL)))
LAY = json.load(open(R + 'layout.json'))
# ---- the dry sand: bed plus wind ripples, lumps, footprints and hollows
r0 = np.random.default_rng(21); WV = [(f * r0.uniform(.75, 1.3) * np.array([math.cos(t), math.sin(t)]), r0.random() * 6.28, b / math.sqrt(6)) for f, b in ((1.1, .020), (2.6, .011), (6, .0050), (13, .0024)) for t in r0.uniform(0, 2 * math.pi, 7)]
NX, NY = 512, 512; _n = r0.normal(size=(NX, NY)); _n = gaussian_filter(_n, 5, mode='wrap'); _n /= _n.std(); _m = gaussian_filter(r0.normal(size=(1024, 1024)), 1.6, mode='wrap'); _m /= _m.std()
nz = lambda x, y, s, t=_n: map_coordinates(t, [np.ravel(x) * s, np.ravel(y) * s], order=1, mode='grid-wrap').reshape(np.shape(x))
def H(x, y, fine=True):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); z = shore.bed(x, y); dry = sea.ramp(x, 2.5, 3.3); far = sea.ramp(np.hypot(x - 3.5, y), 4, 16)
    for k, p, b in WV: z = z + b * np.sin(k[0] * x + k[1] * y + p) * dry
    z = z + far * dry * (.10 * np.sin(x * .45 + 1) * np.sin(y * .30 + 2) + .06 * np.sin(x * .9 + y * .5)); z = z + sea.ramp(x, 7, 14) * (.30 + .22 * np.sin(y * .42 + 1.) + .10 * np.sin(y * 1.1 + x * .3))
    z = z - .75 * sea.ramp(-x, 10.5, 22) - 2.5 * sea.ramp(-x, 22, 70)
    if fine:
        rp = 2 * math.pi / .062 * (x * .93 + y * .36) + 1.4 * nz(x, y, 9.); m = np.clip(.5 + .5 * nz(x, y, 5.) - 1.0 * np.exp(-(np.hypot(x - 3.2, y) / 1.1) ** 2), 0, 1); z = z + dry * m * .0032 * (np.sin(rp) + .25 * np.sin(2 * rp + .8)); z = z + (.0011 + .0030 * dry) * nz(x, y, 42., _m) * sea.ramp(x, .8, 2.8) + .0026 * dry * nz(x, y, 34., _n)
        cx, cy, _ = LAY['castle']; d = np.maximum(np.abs(x - cx) / 1., np.abs(y - cy)); z = z + .010 * np.exp(-(d / .12) ** 6) - .020 * np.exp(-((d - .158) / .016) ** 2) + .010 * np.exp(-((d - .198) / .020) ** 2) * (1 + .5 * nz(x, y, 60., _m))
        for (px, py, rr, dd) in LAY['hollows']: q = np.hypot(x - px, y - py) / rr; z = z - dd * np.exp(-q ** 4) + dd * .45 * np.exp(-((q - 1.22) / .20) ** 2)
        for (fx, fy, th, dp) in FEET: z = z + foot(x - fx, y - fy, th, dp)
    return z
def foot(x, y, th, dp):   # a MicroDuck sole: a rounded block 52 x 40 mm, with a little sand pushed up round it
    if x.ndim:
        o = np.zeros(x.shape); k = (np.abs(x) < .06) & (np.abs(y) < .06)
        if not k.any(): return o
        o[k] = foot_(x[k], y[k], th, dp); return o
    return foot_(x, y, th, dp)
def foot_(x, y, th, dp): u, v = x * math.cos(th) + y * math.sin(th), -x * math.sin(th) + y * math.cos(th); q = (np.abs(u / .027) ** 4 + np.abs(v / .0205) ** 4) ** .25; return -dp * (1 - sea.ramp(q, .88, 1.10)) * (1 - .10 * np.sin(u * 520)) + dp * .42 * np.exp(-((q - 1.24) / .13) ** 2)
def walks():
    o = []
    for w in LAY['walks']:
        p = np.array(w['path'], float); t = np.linspace(0, 1, 400); s = np.linspace(0, 1, len(p)); C = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]; C = np.c_[gaussian_filter(C[:, 0], 22, mode='nearest'), gaussian_filter(C[:, 1], 22, mode='nearest')]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]; D = np.gradient(C, axis=0)
        for k, e in enumerate(np.arange(.03, L[-1], .052)): c = [np.interp(e, L, C[:, i]) for i in (0, 1)]; d = [np.interp(e, L, D[:, i]) for i in (0, 1)]; th = math.atan2(d[1], d[0]); sd = .050 * (1 if k % 2 else -1); o.append((c[0] - math.sin(th) * sd + r0.normal() * .003, c[1] + math.cos(th) * sd + r0.normal() * .003, th + r0.normal() * .07 + .08 * (1 if k % 2 else -1), w.get('depth', .0085) * r0.uniform(.75, 1.2)))
    return o
FEET = walks()
def sandmats(): K.shader('Sand', TEX.rsplit('/', 1)[0] + '/beach.mdl', 'Sand', dict(dif=(F.Asset, Sdf.AssetPath(TEX + '/sand_dif.png')), nor=(F.Asset, Sdf.AssetPath(TEX + '/sand_nor.png')), tile=(F.Float, .40), bump=(F.Float, .9)))
h0 = lambda x, y: float(H(np.float64(x), np.float64(y)))
def stand(p, x, y, yaw, pose, color, sink=.004, tilt=(0, 0)):   # put a duck on the sand, both soles down
    q = P.math.degrees(yaw); fix = duck(p, trs((x, y, 5), q, 1, *tilt), pose, color); z = 5 - soles(p) + h0(x, y) - sink; UsdGeom.Xformable(K.S.GetPrimAtPath(p)).GetOrderedXformOps()[0].Set(trs((x, y, z), q, 1, *tilt)); return fix, z
def lifted(): UsdGeom.XformCommonAPI(K.S.GetPrimAtPath('/World')).SetTranslate(V3(0, 0, LIFT))
def build_set():
    S = stage(R + 'set.usdc'); P.materials(); HV = lambda x, y: H(x, y); g = np.random.default_rng(77); rad = math.radians
    x, y, rz = LAY['umbrella']; P.umbrella('/World/Umbrella', trs((x, y, h0(x, y)), rz)); x, y, rz = LAY['umbrella2']; P.umbrella('/World/Umbrella2', trs((x, y, h0(x, y)), rz), .42, .70, ('ClothTeal', 'ClothYellow'), 10)
    cx, cy, crz = LAY['chair']; cz = h0(cx, cy) - .004; P.chair('/World/Chair', trs((cx, cy, cz), crz)); x, y, rz = LAY['chair2']; P.chair('/World/Chair2', trs((x, y, h0(x, y) - .004), rz), ('ClothCoral', 'ClothWhite'))
    for k, (x, y, rz, c) in enumerate(LAY['towels']): P.towel('/World/Towel%d' % k, HV, x, y, rad(rz), cols=c, seed=k)
    x, y, rz = LAY['cooler']; P.cooler('/World/Cooler', trs((x, y, h0(x, y) - .004), rz)); x, y, rz = LAY['drink']; P.drink('/World/Drink', trs((x, y, h0(x, y) + .119 if rz else h0(x, y))))
    for k, (x, y, rz, tl, c) in enumerate(LAY['boards']): P.board('/World/Board%d' % k, trs((0, 0, .27), 0, 1, -90) * trs((x, y, h0(x, y)), rz, 1, tl), c)
    x, y, rz = LAY['tower']; P.guard_tower('/World/Tower', trs((x, y, h0(x, y)), rz)); x, y, rz = LAY['sign']; P.sign('/World/Sign', trs((x, y, h0(x, y)), rz, 1, 0, 4)); x, y, rz = LAY['castle']; P.castle('/World/Castle', trs((x, y, h0(x, y) - .002), rz))
    for k, (x, y, rz, c, tip) in enumerate(LAY['buckets']): P.bucket('/World/Bucket%d' % k, trs((x, y, h0(x, y) - .003 + (.040 if tip else 0)), rz, 1, 96 if tip else 0), c, full=not tip)
    for k, (x, y, rz, c, up) in enumerate(LAY['spades']): P.spade('/World/Spade%d' % k, trs((x, y, h0(x, y) - .022), rz, 1, 14, 6) if up else trs((x, y, h0(x, y) + .006), rz, 1, 88), c)
    x, y, rz = LAY['driftwood']; P.driftwood('/World/Drift', trs((x, y, h0(x, y)), rz)); x, y, rz = LAY['tube2']; P.swimring('/World/Ring', trs((x, y, h0(x, y) + .028), rz, 1, 3), cols=('VinylTeal', 'VinylYellow'))
    xf('/World/Fronds'); UsdGeom.Imageable(K.S.GetPrimAtPath('/World/Fronds')).CreatePurposeAttr('render')
    for k in range(6): P.frond('/World/Fronds/f%d' % k, trs((0, 0, 0)), .80 + .05 * (k % 3), k, k == 5)
    for k, (x, y, rz, h_, le) in enumerate(LAY['palms']): P.palm('/World/Palm%d' % k, trs((x, y, h0(x, y) - .05), rz), h_, le, k)
    UsdGeom.XformCommonAPI(K.S.GetPrimAtPath('/World/Fronds')).SetTranslate(V3(0, 0, -60))
    # shells along the tide line, starfish, weed, grass on the dunes
    n = 0
    for k in range(150): yy = g.uniform(-7, 7); xx = 2.72 + .10 * math.sin(yy * 1.6) + .05 * math.sin(yy * 4) + abs(g.normal()) * .13 * (1 if k % 3 else 3.5) - .04; s = g.uniform(.35, .85); P.shell('/World/Shells/s%d' % k, trs((xx, yy, h0(xx, yy) + .001), g.uniform(0, 360), s, g.uniform(-14, 14) + (180 if k % 7 == 0 else 0), g.uniform(-12, 12)), k % 3)
    for k, (x, y) in enumerate(LAY['stars']): P.starfish('/World/Star%d' % k, trs((x, y, h0(x, y) - .0005), k * 67, 1, *LAY.get('startilt', (0, -7))))
    m = 900; yy = g.uniform(-9, 9, m); xx = 2.74 + .10 * np.sin(yy * 1.6) + .05 * np.sin(yy * 4) + g.normal(size=m) * .035; t = g.uniform(0, 6.28, m); strands('/World/Weed', np.c_[xx, yy, H(xx, yy) + .002], np.c_[np.cos(t), np.sin(t), g.uniform(-.02, .10, m)], g.uniform(.015, .060, m), 'Weed', .0028, .12)
    P.grass('/World/Grass', H, [(g.uniform(7.2, 12), yy, int(g.uniform(40, 90)), g.uniform(.16, .30)) for yy in g.uniform(-14, 14, 190)] + [tuple(q) for q in LAY['grass']], 3)
    m = 26000; xx, yy = g.uniform(2.6, 5.2, m), g.uniform(-2.6, 2.8, m); inst('/World/Crumbs', [lambda q: lumpball(q, (0, 0, 0), 1, 'CastleSand', 10, .15)], np.c_[xx, yy, H(xx, yy) + .0002], np.zeros(m), g.random(m) ** 7 * .0034 + .0005, rq(m))
    m = 420; xx, yy = g.uniform(1.2, 6, m), g.uniform(-6, 6, m); inst('/World/Pebbles', [lambda q: lumpball(q, (0, 0, 0), (1, .8, .55), 'Stone', 22, .06), lambda q: lumpball(q, (0, 0, 0), (1, .7, .5), 'ShellW', 22, .06)], np.c_[xx, yy, H(xx, yy) + .001], np.arange(m) % 2, g.random(m) ** 3 * .0085 + .0022, qz(g.uniform(0, 6.28, m)))
    headlands(S)
    # ---- ducks on land
    L = LAY['ducks']; st = (-.012, -.066)
    fx, z = None, None; q = legs((.050, -.030, .62), (.050, -.030, .62), (.16, -.16)); q.update(head(-.10, .16, L['lounger'][0], .06)); t = rad(crz); sx = -.030; fx = duck('/World/Lounger', trs((sx, 0, .112), 0, 1, -20) * trs((cx, cy, cz), crz), q, 'teal'); P.sunglasses(fx('head_roll', 'shades'), Gf.Matrix4d(1)); P.sunhat(fx('head_roll', 'sunhat'), trs((.004, 0, .1525), 0, 1, -8)); P.lei(fx('neck_pitch', 'lei'), trs((.026, 0, .060)))
    x, y, yaw, hy = L['builder1']; fx, z = stand('/World/Builder1', x, y, rad(yaw), {**legs((-.014, -.046, .0), (.006, -.046, .0)), **head(-.34, .58, hy, .10)}, 'yellow', tilt=(12, 0)); P.cap(fx('head_roll', 'cap'), trs((.006, 0, .1525), 0, 1, 3), 'ClothTeal', 'ClothWhite')
    x, y, yaw, hy = L['builder2']; fx, z = stand('/World/Builder2', x, y, rad(yaw), {**legs((-.010, -.060), (-.016, -.060)), **head(-.30, .44, hy, -.12)}, 'purple', tilt=(8, 0)); P.sunhat(fx('head_roll', 'sunhat'), trs((.004, 0, .1525), 25, 1, -5), 'ClothYellow')
    x, y, yaw, hy = L['ball']; fx, z = stand('/World/Ballduck', x, y, rad(yaw), {**legs((.016, -.062), (-.040, -.056, -.1)), **head(-.16, -.10, hy, .05)}, 'green'); P.lei(fx('neck_pitch', 'lei'), trs((.026, 0, .060))); P.ball(fx('head_roll', 'ball'), trs((.030, 0, .1545 + .0605), 20, 1, 24, 18))
    x, y, yaw, hy = L['wader']; fx, z = stand('/World/Wader', x, y, rad(yaw), {**legs((.014, -.060), (-.036, -.058, -.1)), **head(-.30, .24, hy, 0)}, 'coral', .008); P.snorkel(fx('head_roll', 'snorkel'), Gf.Matrix4d(1)); P.swimring(fx(None, 'ring'), trs((-.004, 0, .012), 15, .78, 5), cols=('VinylYellow', 'VinylWhite'))
    # ---- light
    d = UsdLux.DomeLight.Define(S, '/World/Sky'); d.CreateTextureFileAttr(TEX + '/sky.hdr'); d.CreateTextureFormatAttr('latlong'); d.CreateIntensityAttr(1250.); UsdGeom.Xformable(d).AddRotateZOp().Set(float(a.get('dome', 0)))
    l = UsdLux.DistantLight.Define(S, '/World/Sun'); l.CreateAngleAttr(.60); l.CreateIntensityAttr(9000.); l.CreateColorAttr(Gf.Vec3f(1., .78, .54)); l.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(V3(*(SUN * 10)), V3(0, 0, 0), V3(0, 0, 1)).GetInverse()); lifted(); S.GetRootLayer().Save(); print('SET OK', flush=True)
def headlands(S):   # rocky points on both sides, which also hide where the copied waves end
    pbr('Rock', (.095, .075, .060), .9, nor='bark_nor', scale=.9, bump=1.5); g = np.random.default_rng(5)
    for k, (sg, yc) in enumerate(((1, 19.5), (-1, -19.5))):
        u, v = np.meshgrid(np.linspace(-11, 16, 420), np.linspace(-6, 30, 420), indexing='ij'); n = sum(gaussian_filter(g.normal(size=u.shape), s) * s * w for s, w in ((30, .95), (12, .75), (5, .50), (2, .22))); rid = 1 - np.abs(n) / (np.abs(n).max() * .6); e = sea.ramp(u, -11, -3 + 2 * np.sin(v)) * sea.ramp(v + 1.2 * np.sin(u * .8), -6, 5); z = -1.2 + e * (3.0 + 2.2 * n + 1.6 * rid + .16 * v); grid('/World/Head%d' % k, np.dstack([u, yc + sg * v, z]), 'Rock', flip=sg < 0)
def build_water():
    S = stage(R + 'water.usdc'); P.materials(); sandmats(); d, f = a.get('sim', 'sim' + os.sep + 'hi'), int(a['f']); q = sea.load('%s%s%sf_%04d.npz' % (R, d, os.sep, f)); oc = sea.Ocean(); V, Fc, N, Fo = sea.surface(q, oc); print('[b] water', len(V), len(Fc), 'foam', np.percentile(Fo, [50, 90, 99]), flush=True)
    K.shader('Sea', TEX.rsplit('/', 1)[0] + '/beach.mdl', 'SeaWater', dict(lace=(F.Asset, Sdf.AssetPath(TEX + '/lace.png')), ripple=(F.Asset, Sdf.AssetPath(TEX + '/ripple_nor.png')), absorb=(F.Color3f, Gf.Vec3f(*map(float, sea.AB)))))
    def water(p, v, fc, n, fo): g = mesh(p, v, fc, 'Sea', n, np.c_[v[:, 0] + .7 * v[:, 2], v[:, 1]]); primvar(g, 'foam', fo); UsdGeom.PrimvarsAPI(g).CreatePrimvar('doNotCastShadows', F.Bool).Set(True); return g
    water('/World/Surf', V, Fc, N, Fo); O = sea.open_sea(oc); m, n = O.shape[:2]; i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij'); fq = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1).reshape(-1, 4); o = O.reshape(-1, 3); nn = normals(o, fq)
    if nn[:, 2].mean() < 0: fq = fq[:, ::-1]; nn = -nn
    water('/World/Sea', o, fq, nn, np.zeros(len(o), np.float32))
    pbr('Froth', (.93, .95, .96), .6); pbr('Drop', (.95, .97, .99), .25); p, rad_, fly = sea.spray(q, int(float(a.get('froth', 3e6)))); print('[b] froth', (~fly).sum(), 'drops', fly.sum(), flush=True)
    for nm, k, mt in (('Froth', ~fly, 'Froth'), ('Drops', fly, 'Drop')):
        for t in range(-2, 3): g = UsdGeom.Points.Define(S, '/World/%s%d' % (nm, t + 2)); kk = np.where(k)[0][::1 if abs(t) < 2 else 2]; g.CreatePointsAttr(A3(p[kk] + np.array((0, t * shore.WY, 0), np.float32))); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(rad_[kk] * 2)); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(), mt)
    # ---- sand, with what the water does to it
    gx, gy = sea.axis(1.1, 5.0, .0055, (-1.5, 8), 1.02), sea.axis(-2.7, 2.9, .0055, (-12, 12), 1.015); gx = np.r_[sea.axis(-9.5, -1.6, .016, (-700, -1.6), 1.05)[:-1], gx[gx > -1.58]]; gx = np.r_[gx, gx[-1] + np.cumsum(.06 * 1.06 ** np.arange(90))]; gy = np.r_[-12 - np.cumsum(.05 * 1.05 ** np.arange(110))[::-1], gy[(gy > -12) & (gy < 12)], 12 + np.cumsum(.05 * 1.05 ** np.arange(110))]
    X, Y = np.meshgrid(gx, gy, indexing='ij'); Z = H(X, Y); Zt = sea.top(q); e = sea.edge(Zt); yw = np.mod(Y + shore.WY / 2, shore.WY); ed = np.interp(yw, np.arange(len(e)) * .02, e) + .02 * nz(X, Y, 14.); line = np.maximum(ed + .52, 2.50 + .10 * np.sin(Y * 1.6) + .05 * np.sin(Y * 4.)) + .03 * nz(X, Y, 9.); wet = np.where(X < ed, 1., 1 - .52 * sea.ramp(X, ed + .30, ed + .30 + np.maximum(line - ed - .30, .12))) * (1 - sea.ramp(X, line - .02, line + .10)); cz, cy_, _ = LAY['castle']; wet = np.maximum(wet, .34 * np.exp(-(np.hypot(X - cz, Y - cy_) / .25) ** 6))
    ca = sea.caustics(V, Fc, SUN); und = sea.ramp(ed - X, -.02, .06); zs = np.interp(X, [-10.2, -9], [0, 0]); dep = np.maximum(0, zs - Z); cg = np.clip(np.where(X > -9.4, ca(X, Y), .95), .05, 2.6); sun = (1 - und)[..., None] + und[..., None] * cg[..., None] * np.exp(-sea.AB * dep[..., None] * 1.1); n, m = X.shape[1], X.shape[0]; i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij'); fs = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4); v = np.dstack([X, Y, Z]).reshape(-1, 3); print('[b] sand', m, n, 'edge %.2f..%.2f' % (e.min(), e.max()), flush=True)
    g = mesh('/World/Sand', v, fs, 'Sand', normals(v, fs), v[:, :2]); primvar(g, 'wet', wet.ravel()); primvar(g, 'sun', sun.reshape(-1, 3)); ducks_at_sea(q, Zt); lifted(); S.GetRootLayer().Save(); open(R + 'scene.usda', 'w').write('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [@./water.usdc@, @./set.usdc@]\n)\n'); print('WATER OK', flush=True)
def wave_at(Zt, x, y, h=.02, r=3):   # water height and upward normal, smoothed over a few centimetres
    Zs = gaussian_filter(np.where(Zt > -8, Zt, 0), r, mode=('nearest', 'wrap')); g = lambda x, y: float(map_coordinates(Zs, [[(x - sea.XO) / h - .5], [((y + shore.WY / 2) % shore.WY) / h - .5]], order=1, mode='grid-wrap')[0]); e = .03; n = np.array((-(g(x + e, y) - g(x - e, y)) / 2 / e, -(g(x, y + e) - g(x, y - e)) / 2 / e, 1.)); return g(x, y), n / np.linalg.norm(n)
def ducks_at_sea(q, Zt):
    s = LAY['surfer']; x, y = s['x'], s['y']; z, n = wave_at(Zt, x, y); print('[b] surfer at z %.3f normal' % z, np.round(n, 2), flush=True); n = np.array(s.get('n', n), float); n /= np.linalg.norm(n); z = s.get('z', z); M = frame((x, y, z + s.get('up', -.004)), s['dir'], n); B = Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0, 1, 0), -s.get('nose', 5))) * M; deck = P.board('/World/SurfBoard', B, 'a')
    p = '/World/Surfer'; yaw = s['side'] * 78; pose = {**legs((.034, -.044, .0), (-.052, -.042, .0), (.20, -.20)), **head(-.34, .42, -s['side'] * 1.05, .08)}; xd, zd = deck(.40); T = lambda h: trs((0, 0, h), yaw, 1, s.get('lean', 8)) * trs((float(xd), 0, float(zd))) * B; up = np.array(B.TransformDir(V3(0, 0, 1))); fx = duck(p, T(.2), pose, 'navy'); o = np.array(B.Transform(V3(float(xd), 0, float(zd)))); gap = soles(p, up) - o @ up; UsdGeom.Xformable(K.S.GetPrimAtPath(p)).GetOrderedXformOps()[0].Set(T(.2 - gap)); P.sunglasses(fx('head_roll', 'shades'), Gf.Matrix4d(1), 'PlasticYellow', 'LensHot'); P.lei(fx('neck_pitch', 'lei'), trs((.026, 0, .060)))
    g = np.random.default_rng(9); m = 9000; t = g.random(m) ** .7 * .16; v0 = g.normal(size=(m, 3)) * (.22, .22, .16) + (-.1, -.2, .85); p0 = np.array((-.27, 0, .004)) + g.normal(size=(m, 3)) * (.012, .030, .003); BM = np.array(B); w = np.c_[p0, np.ones(m)] @ BM; w = w[:, :3] + (np.c_[v0, np.zeros(m)] @ BM)[:, :3] * t[:, None] * 1.1; w[:, 2] -= 4.9 * t ** 2   # spray thrown up by the tail
    q_ = UsdGeom.Points.Define(K.S, '/World/TailSpray'); q_.CreatePointsAttr(A3(w)); q_.CreateWidthsAttr(Vt.FloatArray.FromNumpy((.0010 + .0036 * g.random(m) ** 6).astype(np.float32))); q_.SetWidthsInterpolation('vertex'); bind(q_.GetPrim(), 'Drop')
    s = LAY['floater']; x, y = s['x'], s['y']; z, n = wave_at(Zt, x, y, r=5); print('[b] floater z %.3f' % z, np.round(n, 2), flush=True); M = frame((x, y, z + .010), (math.cos(math.radians(s['yaw'])), math.sin(math.radians(s['yaw'])), 0), n); P.swimring('/World/Float', M); po = legs((.066, -.020, .5), (.066, -.020, .5), (.18, -.18)); po.update(head(-.08, .12, s.get('look', .5), .05)); fx = duck('/World/Floater', trs((-.030, 0, .030), 0, 1, -14) * M, po, 'white'); P.sunglasses(fx('head_roll', 'shades'), Gf.Matrix4d(1), 'PlasticTeal'); P.drink('/World/FloatDrink', trs((.02, -.094, .030), 0, .8) * M)
if 'set' in a: build_set()
if 'water' in a: build_water()
