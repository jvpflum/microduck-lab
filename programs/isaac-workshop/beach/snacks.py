"""The QUACK SNACKS cooler and what is in it, and the coconut drink."""
import math, numpy as np
import kit as K
from kit import *
def materials():
    pbr('CoolerBody', (.66, .165, .105), .34, nor='lump_nor', scale=9, bump=.10); pbr('CoolerWhite', (.80, .79, .755), .38, nor='lump_nor', scale=9, bump=.10); pbr('Gasket', (.16, .17, .18), .7)
    pbr('CocoHusk', (.60, .47, .36), .88, dif='bark_dif', nor='bark_nor', bump=1.5); pbr('CocoFibre', (.30, .185, .095), .8); pbr('CocoMeat', (.90, .875, .80), .42); pbr('CocoMilk', (.93, .80, .62), .10, coat=True); pbr('CocoSkin', (.13, .070, .035), .7)
    pbr('LimeRind', (.13, .34, .035), .38, coat=True, nor='lump_nor', scale=40, bump=.35); pbr('LimePith', (.80, .86, .58), .55); pbr('LimeFlesh', (.42, .66, .12), .16, coat=True, nor='lump_nor', scale=60, bump=.5)
    pbr('MelonFlesh', (.80, .085, .075), .30, nor='lump_nor', scale=34, bump=.6, coat=True); pbr('MelonPale', (.80, .84, .62), .45); pbr('MelonRind', (.045, .20, .055), .34, coat=True); pbr('Seed', (.022, .016, .012), .3, coat=True)
    pbr('PopA', (.86, .12, .16), .20, coat=True, nor='lump_nor', scale=30, bump=.25); pbr('PopB', (.95, .50, .06), .20, coat=True, nor='lump_nor', scale=30, bump=.25); pbr('PopC', (.90, .85, .70), .24, coat=True, nor='lump_nor', scale=30, bump=.25)
    pbr('Cracker', (.72, .42, .14), .72, nor='sand_nor', scale=14, bump=.8); pbr('PaperTray', (1, 1, 1), .75, dif='snack_check'); pbr('SnackBag', (1, 1, 1), .24, dif='snack_bag', coat=True); pbr('SodaLabel', (1, 1, 1), .5, dif='snack_soda'); pbr('Sign_cooler', (1, 1, 1), .42, dif='sign_cooler')
    g = lambda n, c, i: shader(n, 'OmniGlass.mdl', 'OmniGlass', dict(glass_color=(F.Color3f, Gf.Vec3f(*c)), glass_ior=(F.Float, i), thin_walled=(F.Bool, False), frosting_roughness=(F.Float, .04 if n == 'IceCube' else .0)))
    MD = TEX.rsplit('/', 1)[0] + '/beach.mdl'; nt = lambda n: (F.Asset, Sdf.AssetPath('%s/%s.png' % (TEX, n)))   # v5: real glass bottles, soda inside, and ice pops
    for n, ab in (('GlassGreen', (3.2, .8, 2.6)), ('GlassAmber', (.9, 3.5, 9.)), ('GlassClear', (.9, .5, .8))): shader(n, MD, 'BottleGlass', dict(absorb=(F.Color3f, Gf.Vec3f(*ab))))
    for n, ab in (('SodaCola', (55., 140., 230.)), ('SodaLimeV5', (40., 6., 70.)), ('SodaOrangeV5', (4., 26., 140.))): shader(n, MD, 'Soda', dict(absorb=(F.Color3f, Gf.Vec3f(*ab))))
    for n, ab, sc, me in (('PopCherry', (25., 520., 380.), (700., 520., 520.), 0.), ('PopMango', (10., 70., 700.), (700., 620., 420.), 0.), ('PopCream', (8., 14., 40.), (2600., 2500., 2300.), 0.), ('PopLime', (180., 30., 260.), (600., 700., 500.), 0.), ('PopCherryMelt', (25., 520., 380.), (500., 380., 380.), .8), ('PopBlue', (500., 140., 18.), (600., 620., 700.), 0.)): shader(n, MD, 'IcePop', dict(absorb=(F.Color3f, Gf.Vec3f(*ab)), scatter=(F.Color3f, Gf.Vec3f(*sc)), melt=(F.Float, me), nor=nt('lump_nor')))
    pbr('CapMetal', (.85, .80, .70), .28, .9); pbr('CapRed', (.70, .06, .05), .25, .6, coat=True); pbr('CapGreen', (.05, .35, .10), .25, .6, coat=True); pbr('PopWrap', (1, 1, 1), .22, dif='pop_wrap', coat=True); pbr('Paper', (.95, .93, .88), .7)
    for n in ('quackola', 'duckade', 'sunny'): pbr('Label_' + n, (1, 1, 1), .55, dif='label_' + n, nor='weave_nor', scale=60, bump=.15)
    pbr('PopStick', (.86, .72, .52), .7, dif='wood_dif', nor='wood_nor', scale=30, bump=.4)
    g('IceCube', (.99, .997, 1.), 1.31); g('WaterDrop', (.99, 1., 1.), 1.333); g('SodaRed', (.95, .30, .13), 1.36); g('SodaLime', (.70, .93, .30), 1.36); g('SodaOrange', (1., .62, .14), 1.36)
def rrect(hx, hy, r, n=10):
    """a rounded rectangle, anticlockwise, 4 (n + 1) points"""
    r = min(r, hx * .999, hy * .999); o = []
    for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))): a = (q + np.linspace(0, 1, n + 1)) * math.pi / 2; o.append(np.c_[sx * (hx - r) + r * np.cos(a), sy * (hy - r) + r * np.sin(a)])
    return np.concatenate(o)
def loft(p, S, m, n=10):
    """stack rounded rectangles (half x, half y, corner radius, z) and join them. Corners of the profile are rounded by giving more rows."""
    return grid(p, np.stack([np.c_[rrect(a, b, r, n), np.full(4 * n + 4, z)] for a, b, r, z in S]), m, closed=True)
def round_rows(P, e=.0012):   # the same trick as bev, for rows of four numbers
    P = [np.array(q, float) for q in P]; o = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u[[0, 3]]), np.linalg.norm(v[[0, 3]]); k = min(e, .45 * lu, .45 * lv); s, t_ = b + u / max(lu, 1e-9) * k, b + v / max(lv, 1e-9) * k
        for t in (0, .25, .5, .75, 1): o.append((1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * t_)
    return o + [P[-1]]
def cooler(p, M, H0=.104, open_=112):
    """A moulded cool box, 150 mm long, with its lid open. The label is on the +y side, the hinge on the -y side."""
    xf(p, M); X, Y, R = .075, .048, .011
    loft(p + '/body', round_rows([(1e-4, 1e-4, 1e-5, .004), (X - .006, Y - .006, R - .004, .004), (X - .0035, Y - .0035, R, .0075), (X - .0015, Y - .0015, R, .022), (X - .0027, Y - .0027, R, .0232), (X - .0027, Y - .0027, R, .0722), (X - .0010, Y - .0010, R, .0735), (X, Y, R, .0790), (X, Y, R, H0 - .012)]), 'CoolerBody')
    loft(p + '/rim', round_rows([(X - .001, Y - .001, R, H0 - .014), (X + .0028, Y + .0028, R + .002, H0 - .0135), (X + .0028, Y + .0028, R + .002, H0), (X - .0075, Y - .0075, R - .003, H0), (X - .0095, Y - .0095, R - .004, .012), (1e-4, 1e-4, 1e-5, .012)]), 'CoolerWhite'); loft(p + '/seal', round_rows([(X - .0010, Y - .0010, R, H0 - .0005), (X - .0010, Y - .0010, R, H0 + .0012), (X - .0034, Y - .0034, R - .001, H0 + .0012), (X - .0034, Y - .0034, R - .001, H0 - .0005)], .0006), 'Gasket')
    for i, sx in enumerate((-1, 1)):
        for j, sy in enumerate((-1, 1)): cyl(p + '/ft%d%d' % (i, j), (sx * (X - .016), sy * (Y - .016), -.001), .0070, .0056, 'Rubber')
        x = sx * (X + .0006)   # rope handles on bosses, with a wooden grip
        for j, sy in enumerate((-1, 1)): cyl_x(p + '/bs%d%d' % (i, j), (x - sx * .003, sy * .022, .083), sx, .0062, .0090, 'CoolerWhite')
        t = np.linspace(0, 1, 40); u = (2 * t - 1); C = np.c_[x + sx * (.0052 + .0060 * (1 - u * u)), .022 * u, .083 - .026 * (1 - np.abs(u) ** 2.6)]; tube(p + '/rp%d' % i, C, .0019, 'Rope', 12); g = np.abs(u) < .55; tube(p + '/gp%d' % i, C[g], .0042 - .0007 * np.abs(u[g]), 'Wood', 18)
    cyl_x(p + '/dr', (X - .002, -.026, .0135), 1, .0052, .0060, 'CoolerWhite'); cyl_x(p + '/dr2', (X + .0035, -.026, .0135), 1, .0036, .0042, 'Rubber')   # drain plug
    # label: a printed plate with rounded corners in the pressed-in panel
    a = rrect(.0580, .0193, .004, 8); L = np.stack([np.c_[-a[:, 0] * k, np.full(len(a), Y - .0027 + z), .0477 + a[:, 1] * k] for k, z in ((1., 0), (1., .0011), (.988, .0016), (.5, .0016), (1e-3, .0016))]); uv = np.dstack([.5 - L[..., 0] / .116, .5 + (L[..., 2] - .0477) / .0386]); grid(p + '/lab', L, 'Sign_cooler', uv, closed=False)
    grid(p + '/labc', np.stack([L[:, -1], L[:, 0]], 1), 'Sign_cooler', np.stack([uv[:, -1], uv[:, 0]], 1))
    for k, s in enumerate((-1, 1)): cyl_y(p + '/rv%d' % k, (s * .0545, Y - .0012, .0477), 1, .0013, .0012, 'Metal')
    rbox(p + '/catch', (0, Y + .0034, H0 - .0065), (.022, .0030, .0070), 'CoolerWhite', .0012); rbox(p + '/catch2', (0, Y + .0052, H0 - .0050), (.016, .0026, .0022), 'Metal', .0008)
    # lid: the origin is the hinge line, it swings back over the rear edge
    q = p + '/lid'; xf(q, trs((0, Y + .0028, 0)) * Gf.Matrix4d().SetRotate(Gf.Rotation(V3(1, 0, 0), open_)) * trs((0, -Y - .0030, H0 + .0026))); A, B = X + .0040, Y + .0040
    loft(q + '/o', round_rows([(A - .0060, B - .0060, R - .002, .0002), (A, B, R + .003, .0002), (A, B, R + .003, .0120), (A - .0040, B - .0040, R + .001, .0180), (A - .020, B - .018, R, .0184), (A - .022, B - .020, R - .002, .0166), (1e-4, 1e-4, 1e-5, .0166)], .0022), 'CoolerWhite'); loft(q + '/i', round_rows([(A - .0060, B - .0060, R - .002, .0002), (A - .0100, B - .0100, R - .004, .0002), (A - .0125, B - .0125, R - .005, -.0036), (A - .0150, B - .0150, R - .005, -.0036), (A - .0180, B - .0180, R - .006, .0035), (1e-4, 1e-4, 1e-5, .0035)], .0012), 'CoolerWhite')
    for k, s in enumerate((-1, 1)): cyl_x(p + '/hg%d' % k, (s * .042 - .010, -Y - .0046, H0 + .0012), 1, .0030, .020, 'Metal'); rbox(p + '/hp%d' % k, (s * .042, -Y - .0036, H0 - .0075), (.017, .0022, .0130), 'CoolerWhite', .0008)
    rbox(q + '/tg', (0, B + .0010, .0030), (.020, .0034, .0150), 'CoolerWhite', .0012)
    g = np.random.default_rng(4); z0 = .084   # ---- ice, heaped a little towards the back
    m = 250; xx, yy = g.uniform(-1, 1, m) * (X - .019), g.uniform(-1, 1, m) * (Y - .019); lay = g.integers(0, 3, m); zz = z0 - .006 + lay * .0058 + .006 * np.cos(xx / X * 1.4) * np.cos(yy / Y * 1.3) + g.normal(size=m) * .0010
    inst(p + '/ice', [lambda r: rbox(r, (0, 0, 0), (1, 1, 1), 'IceCube', .17, 4), lambda r: rbox(r, (0, 0, 0), (1, .82, .72), 'IceCube', .20, 4)], np.c_[xx, yy, zz], g.integers(0, 2, m), g.uniform(.0085, .0125, m), rq(m, g)); rbox(p + '/fill', (0, 0, .046), (2 * X - .024, 2 * Y - .024, .064), 'CoolerWhite', .006)
    for k, (x, y, rz, ry) in enumerate(((-.050, -.014, 10, -9), (-.026, -.021, 80, 5), (-.037, .010, 200, 15))): bottle(p + '/bt%d' % k, trs((x, y, .050), rz, 1, ry), None, k)
    popsicle(p + '/pop0', trs((.002, -.016, .100), 12, 1, 0, -8), ('PopCherry', 'PopCream'), bite=True); popsicle(p + '/pop1', trs((.016, -.020, .100), -14, 1, 0, -16), ('PopMango', 'PopCherry'), stripes=['PopBlue', 'PopCream', 'PopCherry'])
    wrapped_pop(p + '/wp0', trs((.062, Y + .034, .0080), -84, 1, 0, 90)); wrapped_pop(p + '/wp1', trs((.030, Y + .060, .0068), -118, .92, 0, 86)); popsicle(p + '/pop2', trs((-.004, .021, .0985), 160, 1, 0, -40), ('PopLime', 'PopLime'), melt=True)
    rbox(p + '/melt', (0, 0, .0745), (2 * X - .026, 2 * Y - .026, .0135), 'WaterDrop', .004)   # meltwater pooled between the ice
    melon(p + '/m0', trs((.041, -.004, .090), 16, 1, 0, -14)); melon(p + '/m1', trs((.044, .011, .0890), 4, .92, 0, -24))
    m = 620; s = g.integers(0, 3, m); u = g.uniform(-1, 1, m); h = .004 + .064 * g.random(m) ** 1.4; h = np.where((np.abs(u) < .84) & (s == 0) & (h > .024), h * .30, h)   # condensation: beads on the outside, more of them low down
    pos = np.where((s == 0)[:, None], np.c_[u * (X - .012), np.full(m, Y - .0027), h], np.c_[np.where(s == 1, 1, -1) * (X - .0027), u * (Y - .012), h]); pos[h < .0232] += np.where((s == 0)[:, None], (0, .0012, 0), np.c_[np.where(s == 1, 1, -1) * .0012, 0 * u, 0 * u])[h < .0232]
    r = g.random(m) ** 4 * .0011 + .00028; sc = np.where((s == 0)[:, None], np.c_[r, r * .5, r * 1.15], np.c_[r * .5, r, r * 1.15]); inst(p + '/dew', [lambda q_: sph(q_, (0, 0, 0), 1, 'WaterDrop', 14)], pos, np.zeros(m), sc)
def cyl_x(p, c, s, r, h, m): xf(p, trs(c, 0, 1, 90 * s)); return cyl(p + '/m', (0, 0, 0), r, h, m, n=32)
def cyl_y(p, c, s, r, h, m): xf(p, trs(c, 0, 1, 0, -90 * s)); return cyl(p + '/m', (0, 0, 0), r, h, m, n=32)
def bottle(p, M, c, k):   # v5: a glass bottle, 3 mm crown on a 1 mm wall, soda filled to the shoulder with a meniscus, a wrap-around label and condensation
    kind = (('GlassClear', 'SodaCola', 'Label_quackola', 'CapRed'), ('GlassGreen', 'SodaLimeV5', 'Label_duckade', 'CapGreen'), ('GlassAmber', 'SodaOrangeV5', 'Label_sunny', 'CapMetal'))[k % 3]; xf(p, M)
    O = [(.0110, 0.), (.0118, .0028), (.0118, .042), (.0105, .049), (.0058, .062), (.0050, .0735), (.0058, .0745), (.0058, .0772), (.0049, .0782)]; t_ = .0010   # outer wall, up to the lip
    I = [(.0040, .0775), (.0041, .0735), (.0048, .062), (.0095, .049), (.0108, .042), (.0108, .0040), (.0095, .0032), (1e-4, .0040)]   # inner wall, back down
    lathe(p + '/g', bev([(1e-4, .0006), (.0090, .0006)] + O + I, .0009), kind[0], n=72)
    fill = (.0585, .0560, .0600)[k % 3]; r_at = lambda z: float(np.interp(z, [q[1] for q in I[::-1]], [q[0] for q in I[::-1]])) - .00006
    L = [(1e-4, .0041)] + [(r_at(z), z) for z in np.linspace(.0045, fill - .0008, 30)] + [(r_at(fill) - .0002, fill + .0004), (r_at(fill) - .0012, fill + .00005)] + [(r_at(fill) * q, fill) for q in np.linspace(.8, 0, 6)][:-1] + [(1e-4, fill)]   # the liquid climbs the glass a little at its edge
    lathe(p + '/liq', L, kind[1], n=72)
    a0, a1 = .2, 2 * math.pi - .2; nA = 96; A = np.linspace(a0, a1, nA); zl = np.linspace(.0140, .0385, 30); R_ = .01192   # the label: 320 degrees of paper, with a glued seam
    P = np.stack([np.c_[R_ * np.cos(A), R_ * np.sin(A), np.full(nA, z)] for z in zl]); uv = np.dstack(np.broadcast_arrays(((A - a0) / (a1 - a0))[None], ((zl - zl[0]) / (zl[-1] - zl[0]))[:, None])); slab(p + '/l', P, .00012, kind[2], uv)
    t = np.arange(127) * 2 * math.pi / 126; w = 1 + .075 * np.cos(21 * t)
    grid(p + '/cap', np.stack([np.c_[r * np.cos(t) * (w if i < 3 else 1), r * np.sin(t) * (w if i < 3 else 1), np.full(127, z_)] for i, (r, z_) in enumerate(((.0068, .0738), (.0067, .0762), (.0065, .0785), (.0061, .0796), (.0052, .0801), (1e-5, .0803)))]), kind[3])
    g = np.random.default_rng(50 + k); m = 520; an = g.uniform(0, 2 * math.pi, m); z = g.uniform(.004, .062, m); z = z[(z < .0135) | (z > .0390)] if True else z; m = len(z); an = an[:m]; ro = np.array([np.interp(q, [o[1] for o in O], [o[0] for o in O]) for q in z]); rd = g.random(m) ** 3.5 * .00065 + .00012
    inst(p + '/dew', [lambda q_: sph(q_, (0, 0, 0), 1, 'WaterDrop', 12)], np.c_[(ro + rd * .35) * np.cos(an), (ro + rd * .35) * np.sin(an), z], np.zeros(m), np.c_[rd * .55, rd, rd * 1.15], qz(an))
    mm = 60; az = g.uniform(0, 2 * math.pi, mm); zz = g.uniform(.006, fill - .004, mm); inst(p + '/fizz', [lambda q_: sph(q_, (0, 0, 0), 1, 'GlassClear', 10)], np.c_[(r_at(.02) - .0004) * np.cos(az), (r_at(.02) - .0004) * np.sin(az), zz], np.zeros(mm), g.random(mm) ** 2 * .00022 + .00008)   # bubbles clinging to the inside
def popsicle(p, M, cols, W=.0125, T=.0055, L=.040, bite=False, melt=False, stripes=None):
    """v5 ice pop on a wooden stick: rounded bar of frosted coloured ice. cols: lower and upper flavour; stripes: list of flavours from the bottom;
    bite: two tooth-sized scoops out of the top corner; melt: a softened top and drips down the sides and stick"""
    xf(p, M); z = np.r_[0, np.linspace(.0006, L - W * .6, 22), L - W * .6 + W * .6 * np.sin(np.linspace(.15, math.pi / 2 - .02, 12))]; w = np.where(z > L - W * .6, np.sqrt(np.clip(1 - ((z - L + W * .6) / (W * .6)) ** 2, 0, 1)), 1.); w = np.maximum(w, .04); w[0] = .86; w[-1] = .002; z[-1] += .00005
    if melt: z = z * (1 - .10 * (z / L) ** 3); w = w * (1 + .05 * (z / L) ** 2)
    bands = stripes or [cols[0], cols[1]]; cut = np.linspace(0, len(z), len(bands) + 1).astype(int)
    for i, mat in enumerate(bands):
        a, b = max(cut[i] - (1 if i else 0), 0), cut[i + 1]; rows = [(W * w[j], T * (w[j] ** .6), min(T * .8, W * w[j] * .8) * (w[j] ** .6), z[j]) for j in range(a, b)]
        P = np.stack([np.c_[rrect(r_[0], r_[1], r_[2], 8), np.full(36, r_[3])] for r_ in rows])
        if bite:   # two overlapping bites, each a sphere the size of a front tooth row
            for c, R in (((W * .78, 0., L - .0030), .0072), ((W * .30, 0., L + .0012), .0062)):
                d = P - np.array(c); n = np.linalg.norm(d, axis=-1); k = n < R; P[k] = np.array(c) + d[k] / np.maximum(n[k], 1e-6)[:, None] * R
        grid(p + '/b%d' % i, P, mat, closed=True)
    rbox(p + '/st', (0, 0, -.012), (.0078, .0020, .030), 'PopStick', .0009)   # the stick, rounded at the end, 12 mm inside the ice
    if melt:
        g = np.random.default_rng(7); P_ = []; S_ = []
        for k in range(7):   # runs of syrup down the faces, thickest at the bottom, and a bead at the foot of each
            x0 = g.uniform(-.9, .9) * W; s = g.choice([-1, 1]); h = g.uniform(.006, .022); n = int(h / .0012)
            for q in range(n): t = q / max(n - 1, 1); P_.append((x0 + .0006 * math.sin(q), s * (T * .98), .0008 + h * (1 - t))); S_.append((.0009 + .0006 * t, .00045, .0009 + .0006 * t))
            P_.append((x0, s * T * 1.02, .0002)); S_.append((.0016, .0010, .0018))
        for q in range(4): P_.append((g.uniform(-.002, .002), .0011, -.003 - q * .0035)); S_.append((.0011, .0008, .0014))
        inst(p + '/drip', [lambda q_: sph(q_, (0, 0, 0), 1, bands[0], 14)], np.array(P_), np.zeros(len(P_)), np.array(S_))
def wrapped_pop(p, M, W=.0165, H=.085, T=.0075):   # an ice pop still in its wrapper: a flat tube of printed film, crimped and sealed at both ends
    bag(p, M, W, H, T, 'PopWrap')
def melon(p, M, R=.024, T=.0075):   # a wedge of watermelon, standing on its rind
    xf(p, M); a = np.linspace(math.pi * 1.0, math.pi * 2.0, 70)
    for k, (r0, r1, m) in enumerate(((.0, .84, 'MelonFlesh'), (.84, .92, 'MelonPale'), (.92, 1., 'MelonRind'))):
        e = np.array([(r0, -.5), (r1, -.5), (r1, .5), (r0, .5), (r0, -.5)]); e = np.concatenate([np.linspace(e[i], e[i + 1], 6)[:-1] for i in range(4)] + [e[-1:]]); P = np.stack([np.c_[R * np.maximum(e[:, 0], .004) * math.cos(q), T * e[:, 1], R * np.maximum(e[:, 0], .004) * math.sin(q) + R * .86] for q in a]); grid(p + '/r%d' % k, P, m)
        for j in (0, -1): c = P[j, :-1]; v = np.r_[c, [c.mean(0)]]; n = len(c); f = np.array([(i, (i + 1) % n, n) for i in range(n)]); f = f if j else f[:, ::-1]; mesh(p + '/e%d%d' % (k, j + 1), v, f, m, normals(v, f))
    g = np.random.default_rng(2); n = 26; q = g.uniform(math.pi * 1.10, math.pi * 1.90, n); r = R * g.uniform(.42, .76, n); s = np.where(np.arange(n) % 2, 1, -1); inst(p + '/sd', [lambda q_: lumpball(q_, (0, 0, 0), (.00075, .00045, .0013), 'Seed', 12)], np.c_[r * np.cos(q), s * T * .5, r * np.sin(q) + R * .86], np.zeros(n), np.ones(n))
def bag(p, M, W=.034, H=.092, T=.0165, mat='SnackBag'):   # a crisp packet: puffed up, with crimped ends and creases that run out from them
    xf(p, M); u, v = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(0, 1, 121)); e = np.clip(np.minimum(v, 1 - v) / .10, 0, 1); sw = np.clip((np.minimum(v, 1 - v) - .075) / .30, 0, 1) ** .55; puff = sw * np.clip(1 - np.abs(u) ** 2.4, 0, 1) ** .62; cr = (.0011 * np.sin(u * 23 + 2 * np.sin(v * 9)) + .0008 * np.sin(u * 41 + 1)) * np.exp(-((np.minimum(v, 1 - v) - .12) / .10) ** 2) + .0007 * np.sin(u * 7 + v * 31) * puff; crimp = .00045 * np.sin(v * H * 2 * math.pi / .0016) * (np.minimum(v, 1 - v) < .075); w = W * (1 - .07 * sw * (1 - np.abs(2 * v - 1) ** 2))
    for k, s in enumerate((1, -1)): P = np.dstack([u * w, s * (T * puff + .0003) + cr + crimp, v * H]); grid(p + '/s%d' % k, P, mat, np.dstack([(.5 - s * u * .5) * .5 + (.5 if s < 0 else 0), v]), flip=s < 0)
def duckling(p):   # one cracker in the shape of a duck, 13 mm
    xf(p); lumpball(p + '/b', (0, 0, 0), (.0062, .0044, .0016), 'Cracker', 20, .04); lumpball(p + '/h', (.0046, .0044, 0), (.0029, .0027, .0015), 'Cracker', 16); lumpball(p + '/k', (.0078, .0042, 0), (.0020, .0010, .0011), 'Cracker', 12); lumpball(p + '/t', (-.0060, .0018, 0), (.0022, .0014, .0011), 'Cracker', 12)
def tray(p, M, n=26):   # a paper boat of duck crackers
    xf(p, M); A, B = .026, .017; S = [(A * .80, B * .74, .003, .0006), (A * .83, B * .78, .003, .0010), (A, B, .002, .0150), (A * 1.015, B * 1.02, .002, .0152)]; P = np.stack([np.c_[rrect(a, b, r, 6), np.full(28, z)] for a, b, r, z in [(1e-4, 1e-4, 1e-5, .0006)] + S]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rrect(1, .65, .1, 6), axis=0), axis=1))]; P = np.concatenate([P, P[:, :1]], 1); uv = np.dstack(np.broadcast_arrays(np.r_[l, l[-1] + .3][None] * 2.5, np.linspace(0, 1.1, len(P))[:, None])); slab(p + '/t', P, .0006, 'PaperTray', uv); g = np.random.default_rng(9); inst(p + '/c', [duckling], np.c_[g.uniform(-.8, .8, n) * A * .78, g.uniform(-.7, .7, n) * B * .78, .0050 + .0105 * np.linspace(0, 1, n)], np.zeros(n), g.uniform(.92, 1.08, n), tilted(n, g, .55))
def tilted(n, g, s):   # lying flat, more or less
    o = []
    for _ in range(n): q = (Gf.Rotation(V3(0, 0, 1), g.uniform(0, 360)) * Gf.Rotation(V3(*g.normal(size=3)), float(g.normal() * math.degrees(s) * .6))).GetQuat(); o.append((q.GetReal(), *q.GetImaginary()))
    return np.array(o)
# ---- the coconut
def drink(p, M, straw=None, via=None):
    """A coconut with its top cut off. straw: where the straw ends, in the coconut's own frame; None leans it on the rim."""
    xf(p, M); R = .0285; n = 150; a = np.linspace(0, 2 * math.pi, n + 1); g = np.random.default_rng(6); th = np.linspace(0.02, 2.22, 70); k = g.uniform(0, 6.28, 8)
    wob = 1 + .018 * np.sin(2 * a + k[0]) + .012 * np.sin(3 * a + k[1]); fib = sum(.0034 * w * np.sin(f * a[None] + k[i] + 1.6 * np.sin(th[:, None] * (2 + i))) for i, (f, w) in enumerate(((9, .5), (17, .35), (31, .25), (53, .18)))) ; rr = R * wob[None] * (1 + fib); P = np.dstack([rr * np.sin(th)[:, None] * np.cos(a), rr * np.sin(th)[:, None] * np.sin(a), .0275 - 1.02 * rr * np.cos(th)[:, None]]); P[..., 2] = np.maximum(P[..., 2], .0006); top = P[-1]; uv = np.dstack(np.broadcast_arrays(a[None] / 6.2832 * 2, th[:, None] * .40)); grid(p + '/husk', P, 'CocoHusk', uv, flip=False)
    c = top * (0, 0, 1) + (0, 0, 0); rad = np.hypot(top[:, 0], top[:, 1]); ang = np.c_[np.cos(a), np.sin(a)]; saw = .00025 * np.sin(a * 37) + .0002 * np.sin(a * 61)
    ring_ = lambda f, dz: np.c_[ang * (rad + f)[:, None], top[:, 2] + dz + saw]
    grid(p + '/skin', np.stack([ring_(0, 0), ring_(-.0003, .0004), ring_(-.0012, .0005)]), 'CocoSkin'); grid(p + '/meat', np.stack([ring_(-.0012, .0005), ring_(-.0020, .0007), ring_(-.0046, .0006), ring_(-.0053, .0001), ring_(-.0054, -.0060)]), 'CocoMeat'); zl = float(top[:, 2].mean()) - .0030; s = np.linspace(1, 1e-3, 24)
    grid(p + '/milk', np.stack([np.c_[ang * ((rad - .0052) * q)[:, None], np.full(n + 1, zl) + .0007 * np.exp(-(1 - q) / .04) + .00022 * np.sin(6 * q * 3.1 + a * 2)] for q in s]), 'CocoMilk')
    m = 2600; t = np.arccos(g.uniform(-.55, .96, m)); b = g.uniform(0, 6.2832, m); t = np.clip(t, .25, 2.12); N = np.c_[np.sin(t) * np.cos(b), np.sin(t) * np.sin(b), -np.cos(t)]; r0 = R * np.interp(b, a, wob); p0 = np.c_[r0[:, None] * N[:, :2], .0275 + 1.02 * r0 * N[:, 2]]; T = np.c_[np.cos(t) * np.cos(b), np.cos(t) * np.sin(b), np.sin(t)] + N * g.uniform(.02, .30, m)[:, None] + g.normal(size=(m, 3)) * .22; strands(p + '/hair', p0, T, g.uniform(.0025, .0105, m), 'CocoFibre', .00030, .12)
    inst(p + '/bb', [lambda q_: sph(q_, (0, 0, 0), 1, 'WaterDrop', 12)], np.c_[(lambda q, w: np.c_[q * np.cos(w), q * np.sin(w)])(g.uniform(.0120, .0172, 60), g.uniform(0, 6.28, 60)), np.full(60, zl + .0003)], np.zeros(60), g.random(60) ** 2 * .0008 + .0003)
    zr = float(top[:, 2].mean()); lime(p + '/lw', trs((-.0212, -.0060, zr + .0052), 16, 1, 74)); e = np.array((.0165, .0110, zr + .030)) if straw is None else np.array(straw, float); b0 = np.array((-.004, -.003, .012)); k1 = np.array((.0075, .0052, zr + .019)) if straw is None else np.array((.0035, e[1] * .10, max(zr + .016, e[2] - .010))); C = soft_path([b0, b0 + (k1 - b0) * .55, k1, k1 + (e - k1) * .12 + (0, 0, .0035), k1 + (e - k1) * .5 + (0, 0, .0030), e] if via is None else [b0, b0 + (k1 - b0) * .55, k1] + list(via) + [e], 120); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; i0 = np.argmin(np.linalg.norm(C - k1, axis=1)); r_ = np.full(len(C), .00205); z_ = np.abs(L - L[i0]) < .0050; r_ = r_ + z_ * .00032 * np.sin(L * 2 * math.pi / .0016); w = (np.floor(L / .0052) % 2).astype(int)
    for q in range(2):   # a striped paper straw
        for j, (u, v) in enumerate((min(u, len(C) - 2), v) for u, v in runs(w == q)): tube(p + '/s%d_%d' % (q, j), C[u:min(v + 1, len(C))], r_[u:min(v + 1, len(C))], ('PlasticRed', 'PlasticWhite')[q], 18, cap=v >= len(C))
    sph(p + '/se', C[-1] - (C[-1] - C[-2]) * .05, .0016, 'CocoSkin', 12); parasol(p + '/u', trs((.0040, -.0150, zr - .010), 0, 1, 12, 20)); return C
def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
def soft_path(P, n):
    from scipy.interpolate import PchipInterpolator
    P = np.array(P, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; f = PchipInterpolator(t, P); return f(np.linspace(0, t[-1], n))
def lime(p, M, R=.0118, T=.0030):   # a slice of lime, standing in a cut in the rim
    xf(p, M); lathe(p + '/r', bev([(R - .0013, -T / 2), (R, -T / 2), (R, T / 2), (R - .0013, T / 2)], .0006), 'LimeRind', n=72); lathe(p + '/w', [(1e-5, -T / 2 + .0002), (R - .0012, -T / 2 + .0002), (R - .0012, T / 2 - .0002), (1e-5, T / 2 - .0002)], 'LimePith', n=72)
    for k in range(9):
        a0 = (k + .07) * 2 * math.pi / 9; a1 = (k + .93) * 2 * math.pi / 9; am = (a0 + a1) / 2; A = np.linspace(0, 1, 17); r0, r1 = .0013, R - .0021
        for j, s in enumerate((-1, 1)):
            o = np.r_[[(r0 * math.cos(am), r0 * math.sin(am))], np.c_[r1 * np.cos(a0 + (a1 - a0) * A), r1 * np.sin(a0 + (a1 - a0) * A)]]; c = o.mean(0); P = np.stack([np.c_[c + (o - c) * q, np.full(18, s * (T / 2 - .0002 + h))] for q, h in ((1., 0), (.97, .00022), (.86, .00034), (.4, .00038), (.01, .00038))]); grid(p + '/g%d_%d' % (k, j), P, 'LimeFlesh', closed=True, flip=s > 0)
def parasol(p, M, R=.0215, H=.044):   # paper umbrella on a cocktail stick, with folds and ribs
    xf(p, M); tube(p + '/p', [(0, 0, -.012), (0, 0, H * .6), (0, 0, H + .0022)], np.array([.0007, .0007, .0004]), 'Wood', 10); N = 12
    for k in range(N): s, u = np.meshgrid(np.linspace(.03, 1, 18), np.linspace(0, 1, 9), indexing='ij'); a = (k + u) * 2 * math.pi / N; f = np.sin(math.pi * u); r = R * s * (1 - .035 * f * s ** 3); slab(p + '/g%d' % k, np.dstack([r * np.cos(a), r * np.sin(a), H - .0098 * s ** 1.15 - .0011 * f * s])[:, ::-1], .00022, 'PetalY' if k % 2 else 'Petal'); a = k * 2 * math.pi / N; tube(p + '/r%d' % k, [(R * t * math.cos(a), R * t * math.sin(a), H - .0098 * t ** 1.15 - .0004) for t in np.linspace(.05, 1.0, 10)], .00028, 'Wood', 6)
    cyl(p + '/c', (0, 0, H - .0130), .0017, .0050, 'PetalW'); sph(p + '/k', (0, 0, H + .0012), .0012, 'PetalW', 14)
def cupholder(p, M):   # a wire ring on the chair's arm that carries the coconut. The origin is where the coconut stands
    xf(p, M); ring(p + '/a', (0, 0, .0115), .0262, .0014, 'Metal', 64, 12); ring(p + '/b', (0, 0, .0020), .0165, .0012, 'Metal', 48, 10)
    for k in range(4): a = k * math.pi / 2 + .4; tube(p + '/w%d' % k, soft_path([(.0262 * math.cos(a), .0262 * math.sin(a), .0115), (.0245 * math.cos(a), .0245 * math.sin(a), .0050), (.0165 * math.cos(a), .0165 * math.sin(a), .0020), (.004 * math.cos(a), .004 * math.sin(a), .0016)], 16), .0011, 'Metal', 10)
