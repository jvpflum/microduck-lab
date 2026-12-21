"""Builds the beach.  python build.py set      the sand, props and ducks on land -> set.usdc, land.npz
                     python build.py water sim=sim\\hi f=77   the sea at one moment, wet sand, the ducks in the water -> water.usdc
                     Both are joined by scene.usda."""
import sys, os, math, json, time
import numpy as np
import kit as K, props as P, snacks as N_, wear as W, shore, sea
from kit import *
from scipy.ndimage import gaussian_filter, map_coordinates
a = dict(q.split('=', 1) if '=' in q else (q, 1) for q in sys.argv[1:]); R = ROOT + os.sep; LIFT = 8.   # the renderer tints what lies below z = 0, so lift everything
SUN_AZ, SUN_EL = math.radians(float(os.environ.get('SUN_AZ', 148))), math.radians(float(os.environ.get('SUN_EL', 12))); SUN = np.array((math.cos(SUN_EL) * math.cos(SUN_AZ), math.cos(SUN_EL) * math.sin(SUN_AZ), math.sin(SUN_EL)))
LAY = json.load(open(R + 'layout.json'))
# ---- the dry sand: bed plus wind ripples, lumps, footprints and hollows
r0 = np.random.default_rng(21); WV = [(f * r0.uniform(.75, 1.3) * np.array([math.cos(t), math.sin(t)]), r0.random() * 6.28, b / math.sqrt(6)) for f, b in ((1.1, .020), (2.6, .011), (6, .0050), (13, .0024)) for t in r0.uniform(0, 2 * math.pi, 7)]
NX, NY = 512, 512; _n = r0.normal(size=(NX, NY)); _n = gaussian_filter(_n, 5, mode='wrap'); _n /= _n.std(); _m = gaussian_filter(r0.normal(size=(1024, 1024)), 1.6, mode='wrap'); _m /= _m.std()
nz = lambda x, y, s, t=_n: map_coordinates(t, [np.ravel(x) * s, np.ravel(y) * s], order=1, mode='grid-wrap').reshape(np.shape(x))
def tide(y): return 2.95 + .11 * np.sin(y * 1.31 + .4) + .06 * np.sin(y * 3.3 + 1.) + .025 * np.sin(y * 8.1)   # how far up the last high water came
def dunes(x, y):   # ridges behind the beach: steep towards the sea, hollows blown out between them
    n1, n2, n3 = nz(x, y, 1.6), nz(x + 31, y * 1.3, 3.4), nz(x + 9, y - 14, 7.5); r1 = (1 - np.abs(nz(x * .9 + 50, y * .55, 2.2)).clip(0, 1.4)) ; return sea.ramp(x + .5 * n2, 6.3, 10.5) * (.62 + .30 * n1 + .45 * r1 + .12 * n2 + .035 * n3) + sea.ramp(x + .8 * n1, 12, 20) * (.9 + .5 * n1) + .030 * n3 * sea.ramp(x, 4.6, 6.5)
def castle_d(x, y):   # distance from the castle's middle, as rounded squares that follow its walls
    cx, cy, rz = LAY['castle']; c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz)); u, v = (x - cx) * c + (y - cy) * s, -(x - cx) * s + (y - cy) * c; d = (np.abs(u) ** 5 + np.abs(v) ** 5 + 1e-12) ** .2; return d - .070 * np.exp(-((np.arctan2(v, u) - .85) / .62) ** 2) * sea.ramp(d, .15, .31)   # dug wider at one corner, where the castle can be seen in the water
def ditch(x): return -.50 - (2.86 - x) * .42 + .014 * np.sin(x * 19) + .006 * np.sin(x * 47 + 1)   # the line of the little channel from the moat to the sea
MOAT = -.011   # water level in the moat, from the sand around the castle
def ditch_floor(x, y): return np.minimum(H0C + MOAT - .009, H(x, y, False) - .0035 - .003 * sea.ramp(x, 2.45, 2.75))
def H(x, y, fine=True, marks=True):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); z = shore.bed(x, y); dry = sea.ramp(x, 2.7, 3.4); far = sea.ramp(np.hypot(x - 3.5, y), 4, 16)
    for k, p, b in WV: z = z + b * np.sin(k[0] * x + k[1] * y + p) * dry
    z = z + far * dry * (.06 * np.sin(x * .45 + 1) * np.sin(y * .30 + 2) + .04 * np.sin(x * .9 + y * .5)) + dunes(x, y)
    z = z - .75 * sea.ramp(-x, 10.5, 22) - 2.5 * sea.ramp(-x, 22, 70); z0 = z
    if fine:
        busy = np.exp(-(np.hypot((x - 3.25) / 1.1, (y + .1) / 1.0)) ** 4); w1 = nz(x, y, 7.); ph = 2 * math.pi / (.058 + .010 * np.tanh(nz(x, y, 2.5))) * (x * .95 + y * .31) * 0 + 2 * math.pi / .060 * (x * .95 + y * .31) + 2.1 * w1 + .8 * nz(x, y, 19.); sw = .5 * (1 + np.sin(ph - .55 * np.cos(ph))); m = np.clip(.62 + .55 * nz(x, y, 4.) - .80 * busy, 0, 1)   # wind ripples: long back, short lee side, forking
        z = z + dry * m * .0058 * (sw ** 1.35 - .42) + dry * (.0030 * nz(x, y, 34., _n) + .0016 * nz(x, y, 70., _n)) + (.0004 + .0021 * dry) * nz(x, y, 42., _m) * sea.ramp(x, .8, 2.8) + .0030 * dry * busy * nz(x, y, 55., _n)
        for k, (off, amp) in enumerate(((.0, .0022), (-.16, .0011), (-.29, .0008), (-.43, .0006))): l = tide(y + k * .7) + off + .045 * np.abs(np.sin(y * 2.3 + k * 1.9 + .5 * np.sin(y * 1.1))); z = z + amp * (1 if k == 0 else .30) * np.exp(-((x - l) / (.011 if k == 0 else .020)) ** 2) * (.6 + .5 * nz(x, y, 25.))   # swash marks: thin lines the last runs of water left
        d = castle_d(x, y) * (1 + .035 * nz(x, y, 22.) + .022 * nz(x, y, 60., _n) + .010 * nz(x, y, 60., _m)); lv = 1 - sea.ramp(d, .24, .40); z = z - lv * (z0 - H0C)   # levelled ground, so that the water in the moat can be level too
        z = z + .010 * (1 - sea.ramp(d, .118, .142)) * (1 + .25 * nz(x, y, 50.)) - .027 * sea.ramp(d, .126, .156) * (1 - sea.ramp(d, .186, .216)) + .010 * np.exp(-((d - .236) / .020) ** 2) * (1 + .45 * nz(x, y, 80., _n) + .35 * nz(x, y, 60., _m)) + .0020 * np.exp(-((d - .17) / .06) ** 4) * nz(x, y, 70.) + .0013 * (1 - sea.ramp(d, .15, .20)) * nz(x, y, 90., _m)
        q = np.abs(y - ditch(x)); k = (q < .06) & (x > 1.5) & (x < 2.92)
        if k.any(): z = np.where(k, np.minimum(z + .0035 * np.exp(-((q - .027) / .008) ** 2) * sea.ramp(x, 2.45, 2.7), ditch_floor(x, y) + .020 * (q / .019) ** 2), z)
        for (px, py, rr, dd) in LAY['hollows']: q = np.hypot(x - px, y - py) / rr; z = z - dd * np.exp(-q ** 4) + dd * .45 * np.exp(-((q - 1.22) / .20) ** 2)
        if marks: z = z + extras(x, y)
    return z
def trough(x, y):   # v5: where the wind ripples have their troughs, which collect the coarser, darker grains (same pattern as in H)
    dry = sea.ramp(x, 2.7, 3.4); busy = np.exp(-(np.hypot((x - 3.25) / 1.1, (y + .1) / 1.0)) ** 4); w1 = nz(x, y, 7.); ph = 2 * math.pi / .060 * (x * .95 + y * .31) + 2.1 * w1 + .8 * nz(x, y, 19.); sw = .5 * (1 + np.sin(ph - .55 * np.cos(ph))); m = np.clip(.62 + .55 * nz(x, y, 4.) - .80 * busy, 0, 1); return np.clip(dry * m * 1.3 * (1 - sw) ** 2 * (.7 + .3 * nz(x, y, 23.)), 0, 1)
def extras(x, y):   # what is pressed or washed into the smooth wet sand: prints, hollows that hold water, and threads of water running back
    z = np.zeros(np.shape(x))
    for (fx, fy, th, dp) in FEET:
        if castle_d(np.float64(fx), np.float64(fy)) > .27: z = z + foot(x, y, fx, fy, th, dp)
    for (px, py, rx, ry, dd) in LAY['puddles']: z = z - dd * (1 - sea.ramp(puddle_q(x, y, px, py, rx, ry), .35, 1.15))
    for (y0, x0, w, ph) in RILLS:
        c = rill(x, y0, ph); k = np.abs(y - c) < .03
        if k.any(): z = z - np.where(k, .0011 * np.exp(-((y - c) / w) ** 2) * (1 - sea.ramp(x, x0 - .15, x0)), 0)
    return z
def puddle_q(x, y, px, py, rx, ry): return np.hypot((x - px) / rx, (y - py) / ry) * np.exp(.26 * nz(x, y, 42.) + .15 * nz(x, y, 95.) + .05 * nz(x, y, 60., _m))
_r = np.random.default_rng(8); RILLS = [(y, _r.uniform(2.45, 2.85), _r.uniform(.004, .008), _r.uniform(0, 6)) for y in np.sort(_r.uniform(-3.4, 3.4, 30))]
def rill(x, y0, ph): return y0 + .020 * np.sin(x * 9 + ph) + .008 * np.sin(x * 31 + 2 * ph) + .05 * (x - 2.5) * math.sin(ph)
def foot(X, Y, fx, fy, th, dp):   # a webbed, three-toed print 40 mm long, pressed in, with a crumbled rim
    if X.ndim == 2 and X.shape[0] > 1 and X.shape[1] > 1:   # a grid: only touch the cells near the print
        i0, i1 = np.searchsorted(X[:, 0], (fx - .05, fx + .05)); j0, j1 = np.searchsorted(Y[0], (fy - .05, fy + .05)); o = np.zeros(X.shape)
        if i1 > i0 and j1 > j0: o[i0:i1, j0:j1] = foot_(X[i0:i1, j0:j1], Y[i0:i1, j0:j1], fx, fy, th, dp)
        return o
    k = (np.abs(X - fx) < .05) & (np.abs(Y - fy) < .05); o = np.zeros(X.shape)
    if k.any(): o[k] = foot_(X[k], Y[k], fx, fy, th, dp)
    return o
def foot_(X, Y, fx, fy, th, dp):
    x, y = X - fx, Y - fy; u, v = x * math.cos(th) + y * math.sin(th) + .020, -x * math.sin(th) + y * math.cos(th); D = np.full(np.shape(u), 9.); A = np.arctan2(v, u); R = np.hypot(u, v)
    for a, L in ((0, .0440), (.60, .0385), (-.60, .0385)): t = np.clip((u * math.cos(a) + v * math.sin(a)) / L, 0, 1); D = np.minimum(D, np.hypot(u - t * L * math.cos(a), v - t * L * math.sin(a)) - (.0046 - .0012 * t))
    web = np.maximum(R - (.0300 - .0050 * np.cos(A * 2 * math.pi / .60)), (np.abs(A) - .60) * np.maximum(R, .004)); hull = np.minimum(D, web) + .00035 * nz(X, Y, 170., _m); return -dp * ((1 - sea.ramp(D, -.0030, .0012)) * .62 + (1 - sea.ramp(hull, -.0016, .0016)) * .38) + dp * .34 * np.exp(-((hull - .0050) / .0030) ** 2) * np.clip(.75 + .35 * nz(X, Y, 120., _m) + .55 * nz(X, Y, 520., _m) + .30 * nz(X, Y, 900., _n), 0, 2.2) - dp * .10 * np.exp(-((hull + .0008) / .0010) ** 2) * np.clip(nz(X, Y, 700., _m), 0, 2)   # v5: the rim is a broken bank of pushed-up sand, and bits of the wall have slid in
def walks():
    o = []
    for w in LAY['walks']:
        p = np.array(w['path'], float); t = np.linspace(0, 1, 400); s = np.linspace(0, 1, len(p)); C = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]; C = np.c_[gaussian_filter(C[:, 0], 22, mode='nearest'), gaussian_filter(C[:, 1], 22, mode='nearest')]; L = np.r_[0, np.cumsum(np.hypot(*np.diff(C, axis=0).T))]; D = np.gradient(C, axis=0)
        for k, e in enumerate(np.arange(.02, L[-1] - .01, .070)): c = [np.interp(e, L, C[:, i]) for i in (0, 1)]; d = [np.interp(e, L, D[:, i]) for i in (0, 1)]; th = math.atan2(d[1], d[0]); sd = .036 * (1 if k % 2 else -1); o.append((c[0] - math.sin(th) * sd + r0.normal() * .003, c[1] + math.cos(th) * sd + r0.normal() * .003, th + r0.normal() * .08 - .16 * (1 if k % 2 else -1), w.get('depth', .0068) * r0.uniform(.75, 1.2)))
    return o
FEET = walks(); H0C = float(H(np.float64(LAY['castle'][0]), np.float64(LAY['castle'][1]), False))
def rebind(path, old, new):
    for p in Usd.PrimRange(K.S.GetPrimAtPath(path)):
        if p.HasAPI(UsdShade.MaterialBindingAPI) and str(UsdShade.MaterialBindingAPI(p).GetDirectBinding().GetMaterialPath()).endswith('/' + old): bind(p, new)
def tx(n): return (F.Asset, Sdf.AssetPath('%s/%s.png' % (TEX, n)))
MDL = TEX.rsplit('/', 1)[0] + '/beach.mdl'
def watermats(absorb='9.5,1.25,1.35', scatter='.9,2.1,1.75', milk=.035):   # v5: one place for the water looks, used by the stills and the film
    V3f = Gf.Vec3f; f3 = lambda s: (F.Color3f, V3f(*map(float, s.split(',')))); w = dict(lace=tx('lace'), ripple=tx('ripple_nor'), still=tx('still_nor'), bubble=tx('bubble'), bubble_nor=tx('bubble_nor'))
    K.shader('Sea', MDL, 'SeaWater', dict(**w, absorb=f3(a.get('absorb', absorb)), scatter=f3(a.get('scatter', scatter)), milk=(F.Float, float(a.get('milk', milk))), face_foam=(F.Float, float(a.get('facefoam', .12)))))
    K.shader('Whip', MDL, 'WhiteWater', dict(bubble=tx('bubble'), bubble_nor=tx('bubble_nor'), scatter=f3(a.get('wwout', '110,115,120')), absorb=f3('.9,.12,.10'), skin=(F.Float, .10)))
    K.shader('WhipCore', MDL, 'WhiteWater', dict(bubble=tx('bubble'), bubble_nor=tx('bubble_nor'), scatter=f3(a.get('wwcore', '900,920,940')), absorb=f3('.9,.12,.10'), skin=(F.Float, .0)))
def sandmats():
    K.shader('Sand', MDL, 'Sand', dict(dif=tx('sand5_dif'), nor=tx('sand5_nor'), coarse_dif=tx('sand5c_dif'), coarse_nor=tx('sand5c_nor'), glint=tx('sand5_glint'), coarse_glint=tx('sand5c_glint'), holes=tx('holes'), still=tx('still_nor'), tile=(F.Float, float(a.get('sandtile', .25))), bump=(F.Float, float(a.get('sandbump', 1.0))), glint_weight=(F.Float, float(a.get('glint', 1.0))), glint_rough=(F.Float, float(a.get('glintrough', .05))), dry_lift=(F.Float, float(a.get('drylift', .85)))))   # v5 grains
def rockmat(): K.shader('Rock', MDL, 'Sand', dict(dif=tx('rock_dif'), nor=tx('rock_nor'), holes=tx('holes'), hole_weight=(F.Float, 0.), tile=(F.Float, 1.6), bump=(F.Float, 1.3), wet_tint=(F.Color3f, Gf.Vec3f(.95, 1., 1.02))))
h0c = lambda x, y: float(H(np.float64(x), np.float64(y), False))
def finer(g, lo, hi, h): return np.r_[g[g < lo], np.arange(lo, hi, h), g[g > hi + h * .5]]
h0 = lambda x, y: float(H(np.float64(x), np.float64(y)))
def stand(p, x, y, yaw, pose, color, sink=.004, tilt=(0, 0)):   # put a duck on the sand, both soles down
    q = P.math.degrees(yaw); fix = duck(p, trs((x, y, 5), q, 1, *tilt), pose, color); z = 5 - soles(p) + h0(x, y) - sink; UsdGeom.Xformable(K.S.GetPrimAtPath(p)).GetOrderedXformOps()[0].Set(trs((x, y, z), q, 1, *tilt)); return fix, z
def lifted(): UsdGeom.XformCommonAPI(K.S.GetPrimAtPath('/World')).SetTranslate(V3(0, 0, LIFT))
def sip(arm, path):   # v5: the straw meets the beak from the front, at the corner nearest the drink, so it never passes through the head
    q = W.points(path, trs((0, 0, .0022)) * arm, ('jaw', 'jaw_soft'), True); f = q[q[:, 0] > q[:, 0].max() - .004]; i = f[:, 1].argmin(); xf_ = float(q[:, 0].max()); zc = float(f[:, 2].max() - .008); o = np.array((xf_ + .0019, f[i, 1] + .0060, zc)); print('[b] straw ends at', np.round(o, 3), 'beak front x %.3f' % xf_, 'jaw z', np.round(np.percentile(q[:, 2], [0, 10, 50, 90, 100]), 3), 'front z', np.round(np.percentile(f[:, 2], [0, 50, 100]), 3), flush=True); return o
def straw_clear(arm, path, out=.020):   # the straw's route: up from the coconut, out in front of the face, then straight back to the beak
    e = sip(arm, path); hp = W.points(path, trs((0, 0, .0022)) * arm, W.HEADP); xf_ = float(hp[:, 0].max())
    for _ in range(8):
        via = [np.array((xf_ + out, e[1] * .45, e[2] + .004)), np.array((xf_ + out * .55, e[1] - .002, e[2] + .001))]; yield e, via, hp; out += .006
def in_puddles(g):   # what the last waves left in the hollows: small shells, pebbles and shreds of weed
    sh, pb, wd = [], [], []
    for k, (px, py, rx, ry, dd) in enumerate(LAY['puddles']):
        for i in range(4): t, q = g.uniform(0, 6.28), g.uniform(.2, 1.15); x, y = px + rx * q * math.cos(t), py + ry * q * math.sin(t); P.shell('/World/PudShells/s%d_%d' % (k, i), trs((x, y, h0(x, y) + .0004), g.uniform(0, 360), g.uniform(.15, .34), g.uniform(-18, 18) + (180 if i == 2 else 0), g.uniform(-14, 14)), int(g.choice([0, 1, 1, 2])))
        t = g.uniform(0, 6.28, 26); q = g.uniform(.1, 1.35, 26); pb.append(np.c_[px + rx * q * np.cos(t), py + ry * q * np.sin(t)]); t = g.uniform(0, 6.28, 34); q = np.sqrt(g.uniform(.3, 1.6, 34)); wd.append(np.c_[px + rx * q * np.cos(t), py + ry * q * np.sin(t)])
    pb, wd = np.concatenate(pb), np.concatenate(wd); m = len(pb); inst('/World/PudPebbles', [lambda q, c=c: lumpball(q, (0, 0, 0), (1, .8, .55), c, 18, .07) for c in ('Stone', 'StoneD', 'ShellW', 'StoneR')], np.c_[pb, H(pb[:, 0], pb[:, 1]) + .0003], g.integers(0, 4, m), g.random(m) ** 2.5 * .0046 + .0008, qz(g.uniform(0, 6.28, m))); m = len(wd); t = g.uniform(0, 6.28, m); strands('/World/PudWeed', np.c_[wd, H(wd[:, 0], wd[:, 1]) + .0010], np.c_[np.cos(t), np.sin(t), g.uniform(-.03, .06, m)], g.uniform(.004, .018, m), 'Weed', .0008, .10)
def build_set():
    S = stage(R + 'set.usdc'); P.materials(); HV = lambda x, y: H(x, y); g = np.random.default_rng(77); rad = math.radians
    measure_duck(); rockmat()
    x, y, rz = LAY['umbrella']; P.umbrella('/World/Umbrella', trs((x, y, h0(x, y)), rz)); x, y, rz = LAY['umbrella2']; P.umbrella('/World/Umbrella2', trs((x, y, h0(x, y)), rz), .42, .70, ('ClothTeal', 'ClothYellow'), 10)
    cx, cy, crz = LAY['chair']; CM = trs((cx, cy, 0), crz); cz = np.mean([h0(*np.array(CM.Transform(V3(u, v, 0)))[:2]) for u in (.102, -.145, .12) for v in (-.1, .1)]) - .001; CM = trs((cx, cy, cz), crz); W.lounger('/World/Chair', '/World/Lounger', CM, look=LAY['ducks']['lounger'][0]); x, y, rz = LAY['chair2']; P.chair('/World/Chair2', trs((x, y, h0(x, y) - .004), rz), ('ClothCoral', 'ClothWhite'))
    for k, (x, y, rz, c) in enumerate(LAY['towels']): P.towel('/World/Towel%d' % k, HV, x, y, rad(rz), cols=c, seed=k)
    x, y, rz = LAY['cooler']; N_.cooler('/World/Cooler', trs((x, y, h0(x, y) - .003), rz)); x, y, rz = LAY['snackbag']; N_.bag('/World/SnackBag', trs((x, y, h0(x, y) - .002), rz, 1, 0, -13)); x, y, rz = LAY['tray']; N_.tray('/World/Tray', trs((x, y, h0(x, y) + .0015), rz))
    arm = trs(LAY['drink'][:3]) * CM; N_.cupholder('/World/CupHolder', arm)
    for e_, via, hp in straw_clear(arm * trs((0, 0, 0)), '/World/Lounger'):
        C_ = N_.drink('/World/Drink', trs((0, 0, .0022)) * arm, e_, via); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C_, axis=0), axis=1))]; cc = C_[L_ < L_[-1] - .004]; from scipy.spatial import cKDTree; dmin = float(cKDTree(hp).query(cc)[0].min()); print('[b] straw clears the head by %.1f mm' % ((dmin - .0024) * 1e3), flush=True)
        if dmin > .0024 + .0010: break
        K.S.RemovePrim('/World/Drink')
    for k, (x, y, rz, tl, c) in enumerate(LAY['boards']): P.board('/World/Board%d' % k, trs((0, 0, .27), 0, 1, -90) * trs((x, y, h0(x, y)), rz, 1, tl), c)
    x, y, rz = LAY['tower']; P.guard_tower('/World/Tower', trs((x, y, h0(x, y)), rz)); x, y, rz = LAY['sign']; P.sign('/World/Sign', trs((x, y, h0(x, y)), rz, 1, 0, 4)); x, y, rz = LAY['castle']; P.castle('/World/Castle', trs((x, y, H0C + .008), rz)); K.shader('CastleWet', MDL, 'Castle', dict(dif=tx('castle5_dif'), nor=tx('castle5_nor'), glint=tx('castle5_glint'), glint_weight=(F.Float, .5), tile=(F.Float, .25), bump=(F.Float, float(a.get('castlebump', .55))), foot=(F.Float, LIFT + H0C + .008), tide=(F.Float, float(a.get('damp', .062))))); rebind('/World/Castle', 'CastleSand', 'CastleWet')
    for k, (x, y, rz, c, tip) in enumerate(LAY['buckets']): P.bucket('/World/Bucket%d' % k, trs((x, y, h0(x, y) - .003 + (.040 if tip else 0)), rz, 1, 96 if tip else 0), c, full=not tip)
    for k, (x, y, rz, c, up) in enumerate(LAY['spades']): P.spade('/World/Spade%d' % k, trs((x, y, h0(x, y) - .022), rz, 1, 14, 6) if up else trs((x, y, h0(x, y) + .006), rz, 1, 88), c)
    x, y, rz = LAY['driftwood']; P.driftwood('/World/Drift', trs((x, y, h0(x, y)), rz)); x, y, rz = LAY['tube2']; P.swimring('/World/Ring', trs((x, y, h0(x, y) + .028), rz, 1, 3), cols=('VinylTeal', 'VinylYellow'))
    xf('/World/Fronds'); UsdGeom.Imageable(K.S.GetPrimAtPath('/World/Fronds')).CreatePurposeAttr('render')
    for k in range(6): P.frond('/World/Fronds/f%d' % k, trs((0, 0, 0)), .80 + .05 * (k % 3), k, k == 5)
    for k, (x, y, rz, h_, le) in enumerate(LAY['palms']): P.palm('/World/Palm%d' % k, trs((x, y, h0(x, y) - .05), rz), h_, le, k)
    UsdGeom.XformCommonAPI(K.S.GetPrimAtPath('/World/Fronds')).SetTranslate(V3(0, 0, -60))
    # shells along the tide line, starfish, weed, grass on the dunes
    ct = g.uniform(-6.5, 6.5, 26); ct = ct[np.abs(ct + .5) > .28]; V_ = lambda n, a, b: (lambda c: (tide(c) + g.normal(size=n) * a, c))(ct[g.integers(0, len(ct), n)] + g.normal(size=n) * b)   # the wrack line: weed, shells and pebbles lie in clumps where the last high water left them
    xx, yy = V_(64, .035, .13)
    for k, (x, y) in enumerate(zip(xx, yy)): s = .18 + .42 * g.random() ** 1.6; P.shell('/World/Shells/s%d' % k, trs((x, y, h0(x, y) - .0012 * g.random()), g.uniform(0, 360), s, g.uniform(-16, 16) + (180 if k % 5 == 0 else 0), g.uniform(-14, 14)), int(g.choice([0, 0, 1, 1, 1, 2])))
    for k, (x, y) in enumerate(LAY['stars']): P.starfish('/World/Star%d' % k, trs((x, y, h0(x, y) - .0012), k * 67, (.8, .62, .95)[k % 3], *LAY.get('startilt', (0, -7))))
    m = 3600; xx, yy = V_(m, .022, .060); t = g.uniform(0, 6.28, m); strands('/World/Weed', np.c_[xx, yy, H(xx, yy) + .001 + .009 * g.random(m) ** 2], np.c_[np.cos(t), np.sin(t), g.uniform(-.10, .22, m)], g.uniform(.010, .055, m), 'Weed', .0013, .25)
    m = 900; yy = g.uniform(-7, 7, m); xx = tide(yy) + g.normal(size=m) * .018; t = g.uniform(0, 6.28, m); strands('/World/Weed2', np.c_[xx, yy, H(xx, yy) + .001], np.c_[np.cos(t) * .4, np.sin(t), g.uniform(-.05, .08, m)], g.uniform(.008, .030, m), 'WeedDry', .0010, .15)
    for k in range(16):   # ribbons of kelp
        y = ct[k % len(ct)] + g.normal() * .05; x = tide(y) + g.normal() * .02; an = g.uniform(0, 6.28); t = np.linspace(0, 1, 34); L = g.uniform(.07, .17); C = np.c_[x + L * (t - .5) * math.cos(an) + .016 * np.sin(t * 7 + k), y + L * (t - .5) * math.sin(an) + .016 * np.cos(t * 6 + k * 2)]; n_ = np.array((-math.sin(an), math.cos(an))); w = .0055 * np.sin(np.pi * np.clip(t * .94 + .05, 0, 1)) ** .5; Q = np.stack([np.c_[C + n_ * (w * e)[:, None], H(C[:, 0], C[:, 1]) + .0018 + .0035 * np.abs(np.sin(t * 13 + k)) * (1 - .3 * e * e) + .0012 * np.sin(t * 40 + e * 3) * abs(e)] for e in np.linspace(-1, 1, 5)], 1); slab('/World/Kelp/k%d' % k, Q, .0009, 'Kelp')
    inland = g.uniform(6.4, 17, 2600); yy = g.uniform(-26, 26, 2600); w = nz(inland, yy, 3.0) + .8 * nz(inland * .9 + 50, yy * .55, 2.2); k = w > .55; P.grass('/World/Grass', H, [(x, y, int(g.uniform(30, 85)), g.uniform(.14, .34)) for x, y in zip(inland[k] + g.normal(size=k.sum()) * .25, yy[k] + g.normal(size=k.sum()) * .25)] + [tuple(q) for q in LAY['grass']], 3); print('[b] grass clumps', k.sum(), flush=True)
    ft = np.array([(q[0] - .020 * math.cos(q[2]), q[1] - .020 * math.sin(q[2])) for q in FEET if q[0] > 2.7]); m = 26000; i = g.integers(0, len(ft), m); an_ = g.uniform(0, 6.28, m); rr_ = .027 + g.gamma(2., .0045, m); xx, yy = ft[i, 0] + rr_ * np.cos(an_), ft[i, 1] + rr_ * np.sin(an_);   # v5: crumbs lie on and just outside each print's rim m2 = 24000; an = g.uniform(0, 6.28, m2); cx_, cy_, _ = LAY['castle']; rr = g.uniform(.18, .50, m2); dd_ = castle_d(cx_ + rr * np.cos(an), cy_ + rr * np.sin(an)); k = (dd_ > .222) & (g.random(m2) < np.exp(-((dd_ - .245) / .045) ** 2)); an, rr = an[k], rr[k]; m2 = len(rr); xx = np.r_[xx, cx_ + rr * np.cos(an)]; yy = np.r_[yy, cy_ + rr * np.sin(an)]; m += m2; inst('/World/Crumbs', [lambda q: lumpball(q, (0, 0, 0), (1, .85, .7), 'SandCrumb', 12, .22), lambda q: lumpball(q, (0, 0, 0), (1, .7, .55), 'SandCrumb', 10, .3)], np.c_[xx, yy, H(xx, yy) + .0001], g.integers(0, 2, m), g.random(m) ** 4 * .0022 + .00030, rq(m))   # crumbs beside the prints and round the castle
    bk = [(x, y, .044) for (x, y, rz, c, tip) in LAY['buckets']] + [(x, y, .03) for (x, y, rz, c, up) in LAY['spades']]; m = 9000; i = g.integers(0, len(bk), m); an_ = g.uniform(0, 6.28, m); rr_ = np.array([q[2] for q in bk])[i] + g.gamma(1.6, .010, m); xx = np.array([q[0] for q in bk])[i] + rr_ * np.cos(an_); yy = np.array([q[1] for q in bk])[i] + rr_ * np.sin(an_); inst('/World/BucketCrumbs', [lambda q: lumpball(q, (0, 0, 0), (1, .85, .7), 'SandCrumb', 12, .22)], np.c_[xx, yy, H(xx, yy) + .0001], np.zeros(m), g.random(m) ** 3 * .0024 + .00035, rq(m))   # v5: sand spilled and kicked up round the toys
    m = 110; xx, yy = V_(m, .05, .16); pb = [lambda q, c=c, sh=sh, b=b: lumpball(q, (0, 0, 0), sh, c, 22, b) for c, sh, b in (('Stone', (1, .75, .50), .07), ('StoneD', (1, .85, .60), .05), ('ShellW', (1, .60, .40), .06), ('StoneR', (1, .70, .55), .09))]; inst('/World/Pebbles', pb, np.c_[xx, yy, H(xx, yy) + .0004], g.integers(0, 4, m), g.random(m) ** 2.2 * .0080 + .0016, qz(g.uniform(0, 6.28, m)))
    in_puddles(g); headlands(S)
    # ---- ducks on land
    L = LAY['ducks']; st = (-.012, -.066)
    x, y, yaw, hy = L['builder1']; fx, z = stand('/World/Builder1', x, y, rad(yaw), {**legs((-.014, -.046, .0), (.006, -.046, .0)), **head(-.34, .58, hy, .10)}, 'yellow', tilt=(12, 0)); W.cap(fx('head_roll', 'cap'))
    x, y, yaw, hy = L['builder2']; fx, z = stand('/World/Builder2', x, y, rad(yaw), {**legs((-.010, -.060), (-.016, -.060)), **head(-.30, .44, hy, -.12)}, 'purple', tilt=(8, 0)); W.sunhat(fx('head_roll', 'sunhat'), 'ClothYellow', 8)
    x, y, yaw, hy = L['ball']; fx, z = stand('/World/Ballduck', x, y, rad(yaw), {**legs((.016, -.062), (-.040, -.056, -.1)), **head(-.16, -.10, hy, .05)}, 'green'); W.lei(fx(None, 'lei'), 2); P.ball(fx('head_roll', 'ball'), trs((.034, 0, .1533 + .0612), 20, 1, 24, 18))
    # ---- light
    d = UsdLux.DomeLight.Define(S, '/World/Sky'); d.CreateTextureFileAttr(TEX + '/sky.hdr'); d.CreateTextureFormatAttr('latlong'); d.CreateIntensityAttr(1250.); UsdGeom.Xformable(d).AddRotateZOp().Set(float(a.get('dome', 0)))
    l = UsdLux.DistantLight.Define(S, '/World/Sun'); l.CreateAngleAttr(.60); l.CreateIntensityAttr(9000.); l.CreateColorAttr(Gf.Vec3f(1., .83, .64)); l.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(V3(*(SUN * 10)), V3(0, 0, 0), V3(0, 0, 1)).GetInverse()); lifted(); S.GetRootLayer().Save(); json.dump(dict(ducks={k: {**v, 'root': np.array(UsdGeom.Xformable(S.GetPrimAtPath(k)).GetOrderedXformOps()[0].Get()).tolist()} for k, v in K.JOINTS.items() if 'Rest' not in k}, flags=P.FLAGS), open(R + 'joints.json', 'w')); print('SET OK', flush=True)
def strata(z, x, y, g, thick=.22, dip=(.10, .05)):
    """Layered rock: turns a smooth height into ledges. Hard layers stand up steeply, soft ones lie back. Returns the new height and how light each layer is."""
    c = z + dip[0] * x + dip[1] * y + .10 * nz(x, y, 2.6) + .03 * nz(x, y, 11.); e = np.cumsum(np.r_[-8, g.uniform(.35, 1.7, 160) * thick]); k = np.clip(np.searchsorted(e, c) - 1, 0, 159); t = (c - e[k]) / (e[k + 1] - e[k]); hard = g.uniform(1.4, 5., 160)[k]; t2 = np.where(t < .5, .5 * (2 * t) ** hard, 1 - .5 * (2 - 2 * t) ** hard); lay = g.uniform(.72, 1.14, 160)[k] * (1 - .30 * np.exp(-(t / .08) ** 2)); return z + (t2 - t) * (e[k + 1] - e[k]) * .92, lay
def rocktone(z, lay, x, y, level):   # weathered tops, dark wet foot, a belt of green weed and pale barnacles
    n = nz(x, y, 16.); n2 = nz(x + 7, y + z * 1.3, 60., _n); h = z - level + .07 * n; base = np.stack([1.02 * lay, .96 * lay, .90 * lay], -1); alg = np.exp(-((h - .10) / .11) ** 2) * np.clip(.55 + .5 * n2, 0, 1); bar = np.exp(-((h - .30) / .08) ** 2) * (nz(x * 1.1, y + z, 190., _m) > .75); base = base * (1 - alg[..., None] * .75) + np.array((.20, .27, .10)) * alg[..., None] * .75; base = base * (1 - bar[..., None]) + np.array((1.25, 1.2, 1.1)) * bar[..., None]; return np.clip(base, .05, 1.4), np.clip(1.02 - sea.ramp(h, .12, .48), 0, .90)
def rockgrid(path, P_, lay, level, flip):
    x, y, z = P_[..., 0], P_[..., 1], P_[..., 2]; tone, wet = rocktone(z, lay, x, y, level); m = grid(path, P_, 'Rock', np.dstack([x + .25 * y, y * .9 + z * (1 if not flip else -1) * .9]), flip=flip); primvar(m, 'wet', wet.ravel()); primvar(m, 'sun', tone.reshape(-1, 3)); return m
def headlands(S):   # rocky points on both sides, which also hide where the copied waves end, and boulders that fell from them
    g = np.random.default_rng(5)
    for k, (sg, yc) in enumerate(((1, 19.5), (-1, -19.5))):
        fu = np.interp(np.linspace(0, 1, 1250), (0, .12, .80, 1), (-11, -8, 7, 16)); fv = np.interp(np.linspace(0, 1, 1150), (0, .78, 1), (-6, 5, 30)); u, v = np.meshgrid(fu, fv, indexing='ij'); q = lambda s, a=0: nz(u + a, v * 1. + 40 * k, s); n = .55 * q(1.1) + .30 * q(2.6, 7) + .16 * q(6., 3); rid = 1 - np.abs(q(1.7, 20)).clip(0, 1.5); e = sea.ramp(u, -11, -3 + 1.6 * np.sin(v)) * sea.ramp(v + 1.1 * np.sin(u * .8) + .7 * q(2.2, 11), -5.5, 3.5); z = -1.2 + e * (3.1 + 1.5 * n + 1.2 * rid + .15 * v); crack = np.exp(-(np.abs(q(3.4, 60)) / .022) ** 2) * .22 * (.5 + .5 * np.tanh(q(1.3, 33))) + np.exp(-(np.abs(q(8.5, 90)) / .07) ** 2) * .12; z = z - crack * e; z, lay = strata(z, u, v, g); z = z + e * (.035 * q(22.) + .014 * nz(u, v, 60.)); rockgrid('/World/Head%d' % k, np.dstack([u, yc + sg * v, z]), lay * (1 - .5 * crack / .22), .05, sg < 0)
    for k, (x, y, R, sq) in enumerate(LAY['rocks']): boulder('/World/Boulder%d' % k, x, y, R, sq, 100 + k)
def boulder(path, x, y, R, sq, seed):
    g = np.random.default_rng(seed); a = np.linspace(.001, math.pi - .001, 260); b = np.linspace(0, 2 * math.pi, 521); A, B = np.meshgrid(a, b, indexing='ij'); n = np.dstack([np.sin(A) * np.cos(B), np.sin(A) * np.sin(B), np.cos(A)]); d = np.full(A.shape, 9.)
    for _ in range(17): c = g.normal(size=3); c /= np.linalg.norm(c); d = np.minimum(d, g.uniform(.72, 1.05) / np.maximum(n @ c, .05))   # broken along flat faces
    d = np.minimum(d, 1.25); f = sum(w * np.sin(n @ (g.normal(size=3) * s) + g.uniform(0, 6)) for s, w in [(3, .05)] * 3 + [(7, .022)] * 4 + [(16, .010)] * 5 + [(36, .005)] * 6); P_ = n * (d * (1 + f))[..., None] * R * np.array((1, g.uniform(.75, 1.1), sq)); ce = np.cumsum(np.r_[-2 * R, g.uniform(.5, 1.6, 80) * R * .16]); c = P_[..., 2] + .22 * P_[..., 0] + .010 * np.sin(P_[..., 1] * 30 / (R + .2)); k = np.clip(np.searchsorted(ce, c) - 1, 0, 79); t = (c - ce[k]) / (ce[k + 1] - ce[k]); groove = np.exp(-(t / .10) ** 2) + np.exp(-((1 - t) / .10) ** 2); lay = g.uniform(.72, 1.14, 80)[k] * (1 - .35 * groove); P_[..., :2] *= (1 - .055 * groove + .05 * (g.random(80)[k] - .5))[..., None]; r_ = g.uniform(0, 6.28); X = x + P_[..., 0] * math.cos(r_) - P_[..., 1] * math.sin(r_); Y = y + P_[..., 0] * math.sin(r_) + P_[..., 1] * math.cos(r_); zb = float(H(np.float64(x), np.float64(y), False)); Z = zb + P_[..., 2] + R * sq * .45; Q = np.dstack([X, Y, Z]); Q[:, -1] = Q[:, 0]; tone, wet = rocktone(Z, lay, X, Y, max(zb, .05) - .02); m = grid(path, Q, 'Rock', np.dstack([B * R * .9, Z * .95 + .4 * X]), flip=False); primvar(m, 'wet', wet.ravel()); primvar(m, 'sun', tone.reshape(-1, 3))
CAMS = [v['eye'] for v in json.load(open(R + a.get('cams', 'views.json'))).values()]
def shorefoam(t): return .34 + .66 * sea.ramp(t, .12, 1.15)   # the lace thins out where the water runs up and drains
def build_water():
    S = stage(R + 'water.usdc'); P.materials(); sandmats(); rest = os.path.join(R, a.get('sim', 'sim' + os.sep + 'hi')); f = int(a['f']); fr = [k for k in range(f, f - 8, -1) if os.path.exists(os.path.join(rest, 'f_%04d.npz' % k))]; Qs = [sea.load(os.path.join(rest, 'f_%04d.npz' % k)) for k in fr]; q = Qs[0]; oc = sea.Ocean(); big = sea.Ocean(L=173., wind=5.2, fetch=2600., depth=6., toward=math.radians(4), seed=8, chop=.8); fl = sea.Flow(Qs); sw = sea.Swash(q); EY = [np.array(e) for e in CAMS]; g = np.random.default_rng(31); tick = time.time()
    def say(*m): print('[b] %4.0fs' % (time.time() - tick), *m, flush=True)
    V, Fc, N, Fo, foam = sea.surface(q, oc, sw, fl); say('water', len(V), len(Fc), 'foam', np.percentile(Fo, [50, 90, 99]))
    watermats()
    Fo = Fo * shorefoam(sw.edge(V[:, 1]) - V[:, 0]); silt = lambda v: .30 * sea.ramp(v[:, 0], -1.0, 1.6) * (.6 + .4 * np.tanh(nz(v[:, 0], v[:, 1], 6.)))
    def water(p, v, fc, n, fo, flow=None, calm=None, si=None):
        m = mesh(p, v, fc, 'Sea', n, np.c_[v[:, 0] + .8 * v[:, 2], v[:, 1]]); primvar(m, 'foam', fo); primvar(m, 'calm', np.zeros(len(v)) if calm is None else calm); primvar(m, 'silt', np.zeros(len(v)) if si is None else si); fw = v[:, :2] if flow is None else np.c_[flow]; UsdGeom.PrimvarsAPI(m).CreatePrimvar('flow', F.Float3Array, 'vertex').Set(A3(np.c_[fw, np.zeros(len(v))])); UsdGeom.PrimvarsAPI(m).CreatePrimvar('doNotCastShadows', F.Bool).Set(True); return m
    bx, by = fl.back(V[:, 0], V[:, 1]); bx = bx + .8 * V[:, 2]; tv = sw.edge(V[:, 1]) - V[:, 0]; water('/World/Surf', V, Fc, N, Fo, (bx, by), .45 * (1 - sea.ramp(tv, sw.back, 1.3)), silt(V)); say('flow')
    O = sea.open_sea(oc, big); m, n = O.shape[:2]; i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij'); fq = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1).reshape(-1, 4); o = O.reshape(-1, 3); nn = normals(o, fq)
    if nn[:, 2].mean() < 0: fq = fq[:, ::-1]; nn = -nn
    water('/World/Sea', o, fq, nn, np.zeros(len(o), np.float32))
    # the thin sheet on the sand, with a line of foam along its front and lace behind it
    sh = sw.sheet(-13., 13.); ss = sh.reshape(-1, 3); a_, b_ = sh.shape[:2]; i, j = np.meshgrid(np.arange(a_ - 1), np.arange(b_ - 1), indexing='ij'); fs = np.stack([i * b_ + j, (i + 1) * b_ + j, (i + 1) * b_ + j + 1, i * b_ + j + 1], -1).reshape(-1, 4); sn = normals(ss, fs)
    if sn[:, 2].mean() < 0: fs = fs[:, ::-1]; sn = -sn
    t = sw.edge(ss[:, 1]) - ss[:, 0]; wid = .0085 * (1 + .6 * nz(ss[:, 0] * 0, ss[:, 1], 12.)).clip(.3, 2.2); line = .80 * np.exp(-((t - .003) / wid) ** 2) * sea.ramp(nz(ss[:, 0] * .2, ss[:, 1], 21.) + .5 * nz(ss[:, 0] * 0, ss[:, 1], 60.), -1.1, .7); sfo = np.maximum(foam(ss) * shorefoam(t), line); sx, sy = fl.back(ss[:, 0], ss[:, 1]); bl = .35 + .65 * sea.ramp(t, .02, sw.back); sx, sy = ss[:, 0] + (sx - ss[:, 0]) * bl, ss[:, 1] + (sy - ss[:, 1]) * bl; water('/World/Swash', ss, fs, sn, sfo, (sx, sy), 1 - .55 * sea.ramp(t, .15, sw.back), silt(ss) * .35 * sea.ramp(t, .05, .30)); say('swash', len(ss), 'edge %.2f..%.2f' % (sw.e.min(), sw.e.max()))
    # standing foam: the body of the white water
    from PIL import Image
    lace = np.asarray(Image.open(ROOT + '/tex/lace.png').convert('L'), np.float32) / 255; LN = lace.shape[0]; lk = lambda u, v: lace[(-v * LN).astype(int) % LN, (u * LN).astype(int) % LN]; laced = lambda u, v: .80 * lk(u / 1.10, v / 1.10) + .20 * lk(v / 1.10 * 3.1 + .37, u / 1.10 * 3.1); dots = []; W_ = sea.whip(q, sw)
    W_ = [w_ + (0,) for w_ in W_] + [w_ + (1,) for w_ in sea.whip(q, sw, lev=float(a.get('core', 1.1)))]   # v5: see-through outer shell and dense core
    for k, (v, fc, dn_, core) in enumerate(W_):
        n_ = sea.nrm(v, fc); c = np.cross(v[fc[0, 1]] - v[fc[0, 0]], v[fc[0, 2]] - v[fc[0, 0]])
        uv = np.c_[v[:, 0] + .7 * v[:, 2], v[:, 1] + .5 * v[:, 2]]
        for t in (-1, 0, 1):
            far_ = np.abs(v[fc[:, 0], 1] + t * shore.WY) < 17; cx = v[fc[:, 0], 0]
            for nm, s_ in (('Break', far_ & (cx < 0)), ('Whip', far_ & (cx >= 0))):   # two parts, so that a shot can leave out the long shadow of the breaker
                if s_.any(): u_, f2 = np.unique(fc[s_], return_inverse=True); o_w = mesh('/World/%s%d_%d' % (nm + ('Core' if core else ''), k, t + 1), (v[u_] + (0, t * shore.WY, 0)).astype(np.float32), f2.reshape(-1, 3).astype(np.int32), 'WhipCore' if core else 'Whip', n_[u_], uv[u_]); primvar(o_w, 'dens', dn_[u_])
        if not core: dots.append(sea.froth_dots(v, fc, lambda P_, i, w, dn_=dn_, fc=fc: .30 + .65 * sea.ramp((dn_[fc[i]] * w).sum(1), .2, .8), int(1.7e6 * min(1, len(fc) / 2e5)), g, .016, EY))
    say('whip', sum(len(q_[1]) for q_ in W_))
    # bubbles that give the lace on the water its thickness and its soft edge
    def share(Fx, fo_, u_, v_): return lambda P_, i, w: (lambda f_, l: sea.ramp(l, 1 - f_ - .10, 1 - f_ + .22) * sea.ramp(f_, .02, .12))((fo_[Fx[i]] * w).sum(1), laced((u_[Fx[i]] * w).sum(1), (v_[Fx[i]] * w).sum(1)))
    nb = int(float(a.get('bubbles', 6e6))); fs3 = np.r_[fs[:, [0, 1, 2]], fs[:, [0, 2, 3]]]; near = (np.abs(V[Fc[:, 0], 1]) < 9) & (V[Fc[:, 0], 0] > -6.5) & (Fo[Fc].max(1) > .05); ns = (np.abs(ss[fs3[:, 0], 1]) < 9) & (sfo[fs3].max(1) > .05); dots += [sea.froth_dots(V.astype(np.float64), Fc[near], share(Fc[near], Fo, bx, by), nb, g, .0007, EY, 0.), sea.froth_dots(ss, fs3[ns], share(fs3[ns], sfo, sx, sy), nb // 3, g, .0003, EY, -.15)]; pbr('Froth', (.95, .965, .97), .5); pbr('Drop', (.96, .98, 1.), .12)
    D = np.concatenate([d[0] for d in dots]); Rr = np.concatenate([d[1] for d in dots]); say('bubbles', len(D)); pts('/World/Froth', D, Rr, 'Froth')
    A_, B_, Rs, hp, hu = sea.spray(q, g, int(a.get('reps', 5)))
    for t in (-1, 0, 1):
        o = np.array((0, t * shore.WY, 0), np.float32); k = (np.abs(A_[:, 1] + o[1]) < 16) & (g.random(len(A_)) < (1 if t == 0 else .3))
        if k.any(): c = UsdGeom.BasisCurves.Define(S, '/World/Spray%d' % (t + 1)); c.CreateTypeAttr('linear'); c.CreatePointsAttr(A3(np.stack([A_[k], B_[k]], 1).reshape(-1, 3) + o)); c.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(k.sum(), 2, np.int32))); c.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.repeat(Rs[k] * 2, 2).astype(np.float32))); c.SetWidthsInterpolation('vertex'); bind(c.GetPrim(), 'Drop')
    nm = int(float(a.get('mist', 8e5))); i = g.integers(0, max(len(hp), 1), nm if len(hp) else 0); M = hp[i] + g.normal(size=(len(i), 3)).astype(np.float32) * np.array((.035, .035, .025), np.float32) + hu[i] * g.random((len(i), 1)).astype(np.float32) * -.03; k = M[:, 2] > shore.bed(M[:, 0], M[:, 1]) + .03; pts('/World/Mist', M[k], np.full(k.sum(), .00017, np.float32), 'Drop'); say('spray', len(A_), 'mist', k.sum())
    pb, pr = [], []   # bubbles that gather along the edge of each puddle
    for (px, py, rx, ry, dd) in LAY['puddles']:
        lv = float(np.min(H(np.full(9, px - rx), np.linspace(py - ry * .6, py + ry * .6, 9), False))) + .0005; n = 9000; x_, y_ = px + g.uniform(-1.5, 1.5, n) * rx, py + g.uniform(-1.5, 1.5, n) * ry; dp = lv - H(x_, y_); s_ = (dp > .0002) & (g.random(n) < np.exp(-np.maximum(dp - .0004, 0) / .0007) * (.04 + .9 * (nz(x_, y_, 34.) > .55))); pb.append(np.c_[x_, y_, np.full(n, lv)][s_]); pr.append(.00025 + .0011 * g.random(s_.sum()) ** 4)
    pb, pr = np.concatenate(pb), np.concatenate(pr); inst('/World/PudBubbles', [lambda q_: sph(q_, (0, 0, 0), 1, 'Glass', 14)], pb, np.zeros(len(pb)), np.c_[pr, pr, pr * .85]); say('puddle bubbles', len(pb))
    # ---- sand, with what the water does to it
    gx, gy = sea.axis(1.1, 5.0, .0032, (-1.5, 7.5), 1.012), sea.axis(-2.7, 2.9, .0032, (-12.5, 12.5), 1.010); gx = np.r_[sea.axis(-9.5, -1.6, .020, (-700, -1.6), 1.05)[:-1], gx[gx > -1.58]]; gx = np.r_[gx, gx[-1] + np.cumsum(.05 * 1.022 ** np.arange(260))]; cy_ = np.cumsum(.05 * 1.035 ** np.arange(170)); gy = np.r_[-12.5 - cy_[::-1], gy[(gy > -12.5) & (gy < 12.5)], 12.5 + cy_]
    gx, gy = finer(gx, 2.76, 3.30, .0019), finer(gy, -.72, -.12, .0019); X, Y = np.meshgrid(gx, gy, indexing='ij'); Z = H(X, Y, True, False); ed = sw.edge(Y); high = np.maximum(tide(Y), ed + .18) + .025 * nz(X, Y, 14.); u = np.clip((X - ed) / np.maximum(high - ed, .1), 0, 1.6)
    wet = np.where(X < ed, 1., np.where(u < 1, .99 - .22 * sea.ramp(u, .15, .75) - .40 * sea.ramp(u, .55, 1.), .37 * (1 - sea.ramp(u, 1., 1.0 + .20 / np.maximum(high - ed, .1) * (1 + .4 * nz(X, Y, 20.)).clip(.4, 2))))); wet = np.clip(wet + .05 * nz(X, Y, 18.) * (X > ed) * (wet > .02) * (wet < .95), 0, 1)
    gl = np.where(X > ed, 1 - sea.ramp(u + .10 * nz(X, Y, 5.) + .05 * nz(X, Y, 16.), .10, .66), 1.)   # how whole the film of water is: a mirror at the edge, matte at the tide line
    ms = sea.ramp(gl, .0, .45) * sea.ramp(X, -1.2, -.6); Zs = gaussian_filter(Z, 5); Z = Z * (1 - ms) + Zs * ms; Z = Z + extras(X, Y); say('film')   # a film lies smoothly over grains and small ridges
    for (y0, x0, w, ph) in RILLS: k = np.exp(-((Y - rill(X, y0, ph)) / (w * 1.5)) ** 2) * (1 - sea.ramp(X, x0 - .15, x0)) * (X > ed); gl = np.maximum(gl, .95 * k); wet = np.maximum(wet, .95 * k)
    LV = np.full(X.shape, -9.)   # standing water: every hollow has its own level
    for (px, py, rx, ry, dd) in LAY['puddles']: k = puddle_q(X, Y, px, py, rx, ry) < 1.2; LV[k] = float(np.min(H(np.full(9, px - rx), np.linspace(py - ry * .6, py + ry * .6, 9), False))) + .0005
    for (fx, fy, th, dp) in FEET:
        if fx < float(tide(fy)) - .03 and fx > float(sw.edge(fy)) and castle_d(np.float64(fx), np.float64(fy)) > .27: i0, i1 = np.searchsorted(gx, (fx - .030, fx + .030)); j0, j1 = np.searchsorted(gy, (fy - .030, fy + .030)); LV[i0:i1, j0:j1] = np.maximum(LV[i0:i1, j0:j1], h0c(fx - .012, fy) - .0030)
    pud = sea.ramp(LV - Z, .0000, .0042) * (X > ed); dpt = np.maximum(LV - Z, 0) * (X > ed); Z = np.where(X > ed, np.maximum(Z, LV), Z); near = gaussian_filter(sea.ramp(pud, 0, .3), 7); damp = gaussian_filter(sea.ramp(pud, 0, .3), 18); gl = np.maximum(gl, np.maximum(sea.ramp(pud, 0, .25), .72 * near)); wet = np.maximum(wet, np.maximum(pud, np.clip(1.3 * near, 0, .9))); wet = np.maximum(wet, np.clip(2.2 * damp, 0, .86) * (X > ed))
    cd = castle_d(X, Y) * (1 + .03 * nz(X, Y, 30.)); wet = np.maximum(wet, np.where(cd < .20, .92, .92 * (1 - sea.ramp(cd, .205, .285)))); gl = np.maximum(gl, .68 * (1 - sea.ramp(cd, .18, .235))); dq = np.abs(Y - ditch(X)); k = (X > ed) & (X < 2.95); wet = np.maximum(wet, np.where(k, .92 * (1 - sea.ramp(dq, .020, .055)), 0)); gl = np.maximum(gl, np.where(k, .55 * (1 - sea.ramp(dq, .012, .035)), 0))
    lvl = lambda x, y: np.where(castle_d(x, y) < .225, H0C + MOAT, np.minimum(H0C + MOAT, ditch_floor(x, y) + .0035)); inm = (castle_d(X, Y) < .225) | ((dq < .026) & k); sub = inm & (Z < lvl(X, Y)); gl = np.where((X < ed) | sub, -1., gl)   # sand under water has no film of its own
    wx, wy = np.arange(1.5, 3.30, .003), np.arange(-1.15, -.14, .003); A, B = np.meshgrid(wx, wy, indexing='ij'); W = lvl(A, B) + sea.still(A, B) * .5; eA = sw.edge(B); W = np.where(A < eA + .03, np.minimum(W, shore.bed(A, B) + .001), W); cell = ((castle_d(A, B) < .228) & (castle_d(A, B) > .115)) | ((np.abs(B - ditch(A)) < .026) & (A > eA - .01) & (A < 2.92)); ii, jj = np.nonzero(cell[:-1, :-1] & cell[1:, 1:] & cell[1:, :-1] & cell[:-1, 1:]); nw = len(wy); fm = np.stack([ii * nw + jj, (ii + 1) * nw + jj, (ii + 1) * nw + jj + 1, ii * nw + jj + 1], -1); vm = np.dstack([A, B, W]).reshape(-1, 3); um, fm = np.unique(fm, return_inverse=True); fm = fm.reshape(-1, 4); vm = vm[um]; K.shader('Moat', MDL, 'SeaWater', dict(lace=tx('lace'), ripple=tx('ripple_nor'), still=tx('still_nor'), bubble=tx('bubble'), bubble_nor=tx('bubble_nor'), absorb=(F.Color3f, Gf.Vec3f(9., 5., 5.)), scatter=(F.Color3f, Gf.Vec3f(9., 8.5, 7.)), milk=(F.Float, .0)))
    nmm = normals(vm, fm); o_ = K.mesh('/World/Moat', vm, fm, 'Moat', nmm, vm[:, :2]); [primvar(o_, nme, np.full(len(vm), val)) for nme, val in (('foam', 0.), ('calm', 1.), ('silt', .05))]; UsdGeom.PrimvarsAPI(o_).CreatePrimvar('flow', F.Float3Array, 'vertex').Set(A3(np.c_[vm[:, :2], 0 * vm[:, 0]])); UsdGeom.PrimvarsAPI(o_).CreatePrimvar('doNotCastShadows', F.Bool).Set(True); say('moat', len(vm), 'ground', round(H0C, 4), 'edge at castle %.3f, at y=2 %.3f' % (sw.edge(-.6), sw.edge(2.)))
    ca = sea.caustics(np.r_[V, ss], np.r_[Fc, fs3], SUN); und = sea.ramp(ed - X, -.02, .06); dep = np.maximum(0, -Z) + 6 * dpt; cs = np.where(X > -9.4, ca(X, Y), .95); thin = 1 - sea.ramp(ed - X, sw.back * .7, sw.back * 1.4); cg = np.clip(.30 + .70 * cs + thin * 2.2 * (cs - gaussian_filter(cs, 8)), .50, 2.4); tone = 1 + .045 * nz(X, Y, 3.) + .035 * nz(X, Y, 12.) + .03 * nz(X, Y, 45., _n); dark = sea.ramp(nz(X * 1.4, Y * .5, 9.) + .5 * nz(X * 2, Y * .7, 30.), 1.0, 2.4) * sea.ramp(X, 2.4, 3.0) * (1 - sea.ramp(X, 4.5, 7)); tint = tone[..., None] * (1 - dark[..., None] * np.array((.20, .22, .22))); sun = ((1 - und)[..., None] + und[..., None] * cg[..., None]) * np.exp(-sea.AB * dep[..., None] * .9) * tint; n, m = X.shape[1], X.shape[0]; i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing='ij'); fs = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4); v = np.dstack([X, Y, Z]).reshape(-1, 3); say('sand', m, n)
    k_ = mesh('/World/Sand', v, fs, 'Sand', normals(v, fs), v[:, :2]); primvar(k_, 'wet', wet.ravel()); primvar(k_, 'gloss', gl.ravel()); primvar(k_, 'pud', pud.ravel()); primvar(k_, 'sun', sun.reshape(-1, 3)); primvar(k_, 'coarse', trough(X, Y).ravel().astype(np.float32)); ducks_at_sea(q, sea.top(q), sw); lifted(); S.GetRootLayer().Save(); open(R + 'scene.usda', 'w').write('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [@./water.usdc@, @./set.usdc@]\n)\n'); say('WATER OK')
def pts(path, p, r_, m): g = UsdGeom.Points.Define(K.S, path); g.CreatePointsAttr(A3(p)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy((r_ * 2).astype(np.float32))); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(), m)
def wave_at(Zt, x, y, h=.02, r=3):   # water height and upward normal, smoothed over a few centimetres
    Zs = gaussian_filter(np.where(Zt > -8, Zt, 0), r, mode=('nearest', 'wrap')); g = lambda x, y: float(map_coordinates(Zs, [[(x - sea.XO) / h - .5], [((y + shore.WY / 2) % shore.WY) / h - .5]], order=1, mode='grid-wrap')[0]); e = .03; n = np.array((-(g(x + e, y) - g(x - e, y)) / 2 / e, -(g(x, y + e) - g(x, y - e)) / 2 / e, 1.)); return g(x, y), n / np.linalg.norm(n)
def measure_duck(): xf('/World/Rest', trs((0, 0, -60))); duck('/World/Rest/d', trs((0, 0, 0)), {}, 'white'); W.learn('/World/Rest/d'); K.S.GetPrimAtPath('/World/Rest').SetActive(False)
def ducks_at_sea(q, Zt, sw):
    measure_duck()
    s = LAY['surfer']; x, y = s['x'], s['y']; z, n = wave_at(Zt, x, y); print('[b] surfer at z %.3f normal' % z, np.round(n, 2), flush=True); n = np.array(s.get('n', n), float); n /= np.linalg.norm(n); z = s.get('z', z); M = frame((x, y, z + s.get('up', .007)), s['dir'], n); B = Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0, 1, 0), -s.get('nose', 5))) * M; deck = P.board('/World/SurfBoard', B, 'a')
    p = '/World/Surfer'; yaw = s['side'] * 78; pose = {**legs((.034, -.044, .0), (-.052, -.042, .0), (.20, -.20)), **head(-.34, .42, -s['side'] * 1.05, .08)}; xd, zd = deck(.40); T = lambda h: trs((0, 0, h), yaw, 1, s.get('lean', 8)) * trs((float(xd), 0, float(zd))) * B; up = np.array(B.TransformDir(V3(0, 0, 1))); fx = duck(p, T(.2), pose, 'navy'); o = np.array(B.Transform(V3(float(xd), 0, float(zd)))); gap = soles(p, up) - o @ up; UsdGeom.Xformable(K.S.GetPrimAtPath(p)).GetOrderedXformOps()[0].Set(T(.2 - gap)); W.shades(fx('head_roll', 'shades'), 'PlasticYellow', 'LensHot'); W.lei(fx(None, 'lei'))
    g = np.random.default_rng(9); m = 170000; t = g.random(m) ** .7 * .17; v0 = g.normal(size=(m, 3)) * (.24, .24, .20) + (-.15, -.22, .85); p0 = np.array((-.27, 0, .002)) + g.normal(size=(m, 3)) * (.018, .034, .003); BM = np.array(B); w = np.c_[p0, np.ones(m)] @ BM; dv = (np.c_[v0, np.zeros(m)] @ BM)[:, :3] * 1.1; w = w[:, :3] + dv * t[:, None]; w[:, 2] -= 4.9 * t ** 2; dv[:, 2] -= 9.8 * t; e = dv * g.uniform(.0005, .0020, m)[:, None]   # spray thrown up by the tail
    c = UsdGeom.BasisCurves.Define(K.S, '/World/TailSpray'); c.CreateTypeAttr('linear'); c.CreatePointsAttr(A3(np.stack([w - e, w + e], 1).reshape(-1, 3))); c.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(m, 2, np.int32))); c.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.repeat(.00018 + .0005 * g.random(m) ** 3 + .0016 * g.random(m) ** 24, 2).astype(np.float32))); c.SetWidthsInterpolation('vertex'); bind(c.GetPrim(), 'Drop')
    # the swim ring floats a third under; the duck sits in it with its legs in the water
    s = LAY['floater']; x, y = s['x'], s['y']; z, n = wave_at(Zt, x, y, r=5); n = n * (.5, .5, 1); n /= np.linalg.norm(n); print('[b] floater z %.3f depth %.3f' % (z, z - h0(x, y)), flush=True); M = trs((0, 0, .010 - .032), 0) * frame((x, y, z), (math.cos(math.radians(s['yaw'])), math.sin(math.radians(s['yaw'])), 0), n); po = {**legs((.030, -.060, .25), (.004, -.064, .15), (.12, -.12)), **head(-.22, .26, s.get('look', .5), .05)}; fx = duck('/World/Floater', M, po, 'white'); W.shades(fx('head_roll', 'shades'), 'PlasticTeal'); W.ring_(fx(None, 'ring'), ('VinylCoral', 'VinylWhite')); W.lei(fx(None, 'lei'), 5); N_.drink('/World/FloatDrink', trs((.030, -.083, .060), 0, .72) * M)
    s = LAY['wader']; x, y = s['x'], s['y']; b = h0(x, y); z, n = wave_at(Zt, x, y, r=5); print('[b] wader water %.3f deep' % (z - b), flush=True); p = '/World/Wader'; yaw = s['yaw']; fx, zz = stand(p, x, y, math.radians(yaw), {**legs((.014, -.062), (-.030, -.060, -.1)), **head(-.30, .30, s['look'], 0)}, 'coral', .004); print('[b] wader ring sits %.3f above the water' % (zz + .032 - z), flush=True); W.mask(fx('head_roll', 'mask')); W.ring_(fx(None, 'ring'), ('VinylYellow', 'VinylWhite'), tilt=3)
if __name__ == '__main__':
    if 'set' in a: build_set()
    if 'water' in a: build_water()
