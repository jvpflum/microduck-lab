"""Moves the ducks, the flags, the surfboard's spray and the camera.  python motion.py  -> film/mot_####.usdc, film/cam.json

The swim rings float on the simulated water: they follow its height, its slope and its current, but the water does not feel them.
The surfer follows a path that is fitted to the simulated wave face. The other ducks make small moves that are set by hand."""
import sys, json, math, os
import numpy as np
import film, kit as K, shore, sea, props as P, build as B
from film import FD, FPS, S0, N, T, WY, XO
from kit import *
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.interpolate import PchipInterpolator
a = film.a; ramp = sea.ramp; J = json.load(open(FD + 'joints.json')); J['ducks'].update(J['sea']); LAY = B.LAY; M4 = lambda m: Gf.Matrix4d(*np.array(m).ravel().tolist()); tv = np.arange(N) / 25.; ts = np.array([T(k) for k in range(N)])
X = XO + (np.arange(int((4 - XO) / .02)) + .5) * .02; Y = -WY / 2 + (np.arange(round(WY / .02)) + .5) * .02; BED = shore.bed(X[:, None], Y[None]); i0, i1 = np.searchsorted(X, (-9.5, 3.4)); j0, j1 = np.searchsorted(Y, (-1.5, 7.5))
def level():   # height of the water, where the ducks are, over time
    f = FD + 'level.npz'
    if os.path.exists(f): d = np.load(f); return d['Z'], d['U']
    Zs, Us = [], []
    for s in range(S0 - 40, S0 + N + 1): q = np.load(FD + 'pre_%04d.npz' % min(max(s, film.FIRST), film.LAST)); Z = np.where(np.isnan(q['Z']), BED, q['Z'])[i0:i1, j0:j1]; Zs.append(Z.astype(np.float32)); Us.append(q['g'].astype(np.float32))
    np.savez(f, Z=np.array(Zs), U=np.array(Us)); return np.array(Zs), np.array(Us)
ZT, UT = level(); ZS = gaussian_filter(ZT, (2, 4, 4)); xs, ys = X[i0:i1], Y[j0:j1]
def at(F, f, x, y): return float(map_coordinates(F[int(f)], [[(x - xs[0]) / .02], [(y - ys[0]) / .02]], order=1, mode='nearest')[0])
def slope(f, x, y, e=.05, m=.75): g = np.array((at(ZS, f, x + e, y) - at(ZS, f, x - e, y), at(ZS, f, x, y + e) - at(ZS, f, x, y - e))) / 2 / e; return g * min(1, m / (np.linalg.norm(g) + 1e-9))
def current(f, x, y): c = [[(x - XO) / .05 - .5], [(y + WY / 2) / .05 - .5]]; return np.array([float(map_coordinates(UT[int(f)][m], c, order=1)[0]) for m in (0, 1)])
key = lambda t, v: PchipInterpolator(t, np.array(v, float))
# ---- the surfer: how far along the wave, then where its face is there
yk = key((6.6, 7.2, 7.9, 8.3, 8.5, 8.7, 8.9, 9.1, 9.3, 9.8), json.loads(a.get('ys', '[-1.2,-0.8,0.35,1.2,1.75,2.35,2.95,3.45,3.8,4.2]')))
def face(f, y, fr):   # x on the front of the wave at a share fr of its height
    j = int(round((y - ys[0]) / .02)); z = ZS[f][:, max(j - 4, 0):j + 5].mean(1); b = BED[i0:i1, j0 + j]; c = int(np.argmax(np.where(z - b > .03, z, -9))); lo = z[c:c + 75].min() if c + 5 < len(z) else z[c]; L = lo + fr * (z[c] - lo); q = np.where(z[c:] < L)[0]; return xs[min(c + (q[0] if len(q) else 5), len(xs) - 1)], z[c], lo
def surfer():
    n = N + 40; tt = (S0 - 40 + np.arange(n)) / FPS; y = yk(tt); F = [face(f, y[f], .42 + .10 * math.sin(tt[f] * 7.)) for f in range(n)]; x = np.array([q[0] for q in F]); x = gaussian_filter1d(np.maximum.accumulate(x), 5); hold = key((6.0, 8.0, 10.9), (9, 9, 9))(tt); x = np.minimum(x, hold); z = np.array([at(ZS, f, x[f], y[f]) for f in range(n)]); g = np.array([slope(f, x[f], y[f]) for f in range(n)]); z = gaussian_filter1d(z, 4); g = gaussian_filter1d(g, 5, axis=0)
    if 'v' in a:
        for f in range(40, n, 10): print('t %.2f  x %.2f y %.2f z %.2f  crest %.2f trough %.2f  bed %.2f slope %s' % (tt[f], x[f], y[f], z[f], F[f][1], F[f][2], shore.bed(x[f], y[f]), np.round(g[f], 2)))
    return x, y, z, g
SX, SY, SZ, SG = surfer(); hd = key((6.6, 8.2, 8.6, 8.9, 9.15, 9.5, 10.1, 10.9), (40, 26, 14, 20, 38, 62, 58, 50))   # heading, degrees from along-shore towards the beach
BOARD0 = M4(J['props']['/World/SurfBoard']); REL = M4(J['ducks']['/World/Surfer']['root']) * BOARD0.GetInverse()
def board(f):
    t = (S0 - 40 + f) / FPS; h = math.radians(float(hd(t)) + 7 * math.sin(t * 8.)); gz = SG[f]; n = np.array((-gz[0], -gz[1], 1.)); d = np.array((math.sin(h), math.cos(h), 0.)); side = np.array((d[1], -d[0], 0.)); n = n / np.linalg.norm(n); n = n + side * (.10 + .14 * math.sin(t * 8. + .6)) * -1; return Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0, 1, 0), -5 - 2 * math.sin(t * 9.))) * frame((SX[f], SY[f], SZ[f] + .006), d, n)
# ---- what floats
def floats(x, y, yaw, push, low=.02):
    n = N + 40; v = np.zeros(2); o = []; p = np.array((x, y)); z = at(ZS, 0, x, y); vz = 0.; sl = np.zeros(2); w = 0.
    for f in range(n):
        dt = 1 / FPS; u = np.clip(current(f, *p), -2.2, 2.2); v += ((u * push * float(ramp(z - .022 - shore.bed(*p) - low, -.01, .03)) - v) * 3.2) * dt; p = p + v * dt; zt = at(ZS, f, *p); vz += ((zt - z) * 260 - vz * 19) * dt; z += vz * dt; z = max(z, zt - .055); g = slope(f, *p, .08, .55); sl += (g - sl) * 9 * dt; w += (float(np.cross(sl, v)) * 14 - w * 1.2) * dt; yaw += w * dt; o.append((p[0], p[1], z, sl[0], sl[1], yaw))
    return np.array(o)
fw = LAY['floater']; wd = LAY['wader']; FL = floats(float(a.get('fx', -.50)), fw['y'] + .10, fw['yaw'], float(a.get('push', .34))); WD = floats(wd['x'], wd['y'], wd['yaw'], float(a.get('pushw', .22)), float(np.array(J['ducks']['/World/Wader']['root'])[3][2]) - float(shore.bed(wd['x'], wd['y'])))
for f in range(len(FL)):   # two rings cannot be in one place
    d = FL[f, :2] - WD[f, :2]; r = np.linalg.norm(d); FL[f, :2] += d / (r + 1e-6) * max(0, .262 - r)
FL[:, :2] = gaussian_filter1d(FL[:, :2], 3, axis=0)
from pxr import Sdf as _Sdf
BLINK = J['ducks']['/World/Ballduck']['links']['head_roll'][0] + '/ball/i'; _SET = Usd.Stage.Open(B.R + 'set.usdc', Usd.Stage.LoadNone); BALL0 = _SET.GetAttributeAtPath(BLINK + '.xformOp:transform:m').Get()
if 'v' in a:
    for f in range(40, N + 40, 12): print('t %.2f  floater %s  wader %s bed %.2f' % ((S0 - 40 + f) / FPS, np.round(FL[f], 2), np.round(WD[f], 2), shore.bed(*WD[f, :2])))
# ---- joints
def pose(path, **q):
    d = J['ducks'][path]; p = dict(d['pose']); p.update({k: v if k in ('left_hip_pitch', 'left_knee', 'left_ankle', 'right_hip_pitch', 'right_knee', 'right_ankle') else p.get(k, 0) + v for k, v in q.items()}); o = {}
    for k, v in p.items(): l, M, sg = d['links'][k]; o[l + '.xformOp:transform:pose'] = Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0, 0, 1), math.degrees(v * sg))) * M4(M)
    return o
def squat(path, l, r, dz, dx=0.):   # both feet stay where they are while the body sinks by dz and shifts by dx
    q = {}
    for s, (x, z, f) in (('left', l), ('right', r)): h = K.ik(x - dx, z + dz, f); q.update({s + '_hip_pitch': h[0], s + '_knee': h[1], s + '_ankle': h[2]})
    return q
bump = lambda t, c, w: math.exp(-((t - c) / w) ** 2); sn = lambda t, f, p=0.: math.sin(2 * math.pi * f * t + p)
def ducks(k):
    t = tv[k]; f = k + 40; o = {}; root = lambda p, m: o.__setitem__(p + '.xformOp:transform:m', m); R0 = lambda p: M4(J['ducks'][p]['root'])
    dig = .5 + .5 * sn(t, .55); p = '/World/Builder1'; o.update(pose(p, neck_pitch=.16 * dig, head_pitch=.10 * dig, head_yaw=.10 * sn(t, .13), head_roll=.05 * sn(t, .31), **squat(p, (-.014, -.046, 0), (.006, -.046, 0), .004 * dig))); root(p, trs((0, 0, -.004 * dig)) * R0(p))
    pat = max(0, sn(t, .42, .8)); turn = ramp(t, 4.6, 5.5) * (1 - ramp(t, 8.6, 9.6)); p = '/World/Builder2'; o.update(pose(p, neck_pitch=.12 * pat - .10 * turn, head_pitch=.12 * pat - .16 * turn, head_yaw=.12 * sn(t, .17, 1.) + .75 * float(turn), head_roll=.06 * sn(t, .23), **squat(p, (-.010, -.060, 0), (-.016, -.060, 0), .005 * pat))); root(p, trs((0, 0, -.005 * pat)) * R0(p))   # looks up when the wave breaks
    bx, by, byaw = json.loads(a['ball']) if 'ball' in a else LAY['ducks']['ball'][:3]; p = '/World/Ballduck'; sx = .0045 * sn(t, .47) + .0022 * sn(t, .93, 1.); wob = .075 * sn(t, .47, .9) + .03 * sn(t, 1.1); rol = .07 * sn(t, .36, .4); old = LAY['ducks']['ball']; dz = B.h0(bx, by) - B.h0(old[0], old[1]); o.update(pose(p, neck_pitch=wob * .6, head_pitch=-wob * .9, head_roll=rol, head_yaw=.10 * sn(t, .19), **squat(p, (.016, -.062, 0), (-.040, -.056, -.1), .0015 + .0015 * sn(t, .94), sx))); m = np.array(R0(p)); c, s = math.cos(math.radians(byaw)), math.sin(math.radians(byaw)); m[:3, :3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]; m[3, 0], m[3, 1] = bx, by; m[3, 2] += dz; root(p, trs((sx, 0, -.0015 - .0015 * sn(t, .94))) * Gf.Matrix4d(*m.ravel().tolist()))
    c = np.array(BALL0)[3, :3]; o['BALL'] = trs(-c) * trs((0, 0, 0), 9 * sn(t, .05) + 4 * sn(t, .47, 2.2), 1, 7 * sn(t, .47, 2.2) + 3 * sn(t, 1.1, 1.), 6 * sn(t, .36, 1.6)) * trs(c) * BALL0   # the ball rocks about its own middle on top of its place in the still
    sip = ramp(t, 2.6, 3.5) * (1 - ramp(t, 5.6, 6.6)) + ramp(t, 9.4, 10.4); p = '/World/Lounger'; o.update(pose(p, head_yaw=.42 * float(1 - sip) + .02 * sn(t, .2), neck_pitch=-.07 * float(1 - sip) + .012 * sn(t, .9) * float(sip), head_pitch=.03 * sn(t, .25) * float(1 - sip), head_roll=-.05 * float(1 - sip)))
    for p, Q, s in (('/World/Floater', FL[f], fw), ('/World/Wader', WD[f], wd)):
        x, y, z, gx, gy, yaw = Q; n = np.array((-gx, -gy, 1.)); n /= np.linalg.norm(n); yw = math.radians(yaw); kick = sn(t, .9 if p[7] == 'F' else .7); stand_ = None
        zr = z + (.010 - .032)   # the ring floats a third under
        if p == '/World/Wader': zl = float(M4(J['ducks'][p]['root'])[3][2]) + B.h0(x, y) - B.h0(wd['x'], wd['y']); up = ramp(zr - zl, -.004, .020); zr = max(zr, zl); n = n * up + np.array((0, 0, 1.)) * (1 - up); n /= np.linalg.norm(n)
        else: up = 1.
        M = frame((x, y, zr), (math.cos(yw), math.sin(yw), 0), n); root(p, M); au = float(up); look = .30 * sn(t, .16, .5)
        q = dict(neck_pitch=.05 * sn(t, .5) - .10 * float(min(1, abs(gx) * 2)), head_pitch=.05 * sn(t, .43, 1.), head_yaw=look, head_roll=.07 * sn(t, .3)); b0 = J['ducks'][p]['pose']
        for sd, sg in (('left', 1), ('right', -1)): q.update({sd + '_hip_pitch': b0[sd + '_hip_pitch'] + .22 * sg * kick * au, sd + '_knee': b0[sd + '_knee'] + .16 * sg * kick * au, sd + '_ankle': b0[sd + '_ankle']})
        o.update(pose(p, **q))
        if p == '/World/Floater': root('/World/FloatDrink', trs((.030, -.083, .060), 0, .72) * M)
    Bm = board(f); root('/World/SurfBoard', Bm); t_ = ts[k]; cr = .006 + .006 * math.sin(t_ * 8.); o.update(pose('/World/Surfer', neck_pitch=.12 * math.sin(t_ * 8. + 1.), head_pitch=-.06 * math.sin(t_ * 8.), head_yaw=.18 * math.sin(t_ * 3.), head_roll=.10 * math.sin(t_ * 8. + .5), **squat('/World/Surfer', (.034, -.044, 0), (-.052, -.042, 0), cr))); root('/World/Surfer', trs((0, 0, -cr)) * REL * Bm); return o
# ---- spray from the tail, and the foam trail on the water behind the board
_g = np.random.default_rng(5); HN = _g.normal(size=(1 << 20, 3)).astype(np.float32); HU = _g.random((1 << 20, 4), dtype=np.float32)
BP = np.stack([np.array(board(f)) for f in range(N + 40)]); carve = np.array([abs(math.sin(((S0 - 40 + f) / FPS) * 8. + .6)) for f in range(N + 40)]); sp = np.r_[0, np.linalg.norm(np.diff(BP[:, 3, :3], axis=0), axis=1)] * FPS
def trail(k, rate, life, seed):   # the ones that were thrown out in the last `life` seconds: number, age, and the board at that moment
    t = (k + 40) / FPS; i = np.arange(math.ceil((t - life) * rate), math.floor(t * rate)); te = i / rate; age = t - te; f = np.clip(te * FPS, 0, N + 38.999); j = f.astype(int); w = (f - j)[:, None, None]; M = BP[j] * (1 - w) + BP[j + 1] * w; h = (i * 2654435761 + seed) % (1 << 20); return h, age.astype(np.float32), M, np.interp(f, np.arange(N + 40), carve), np.interp(f, np.arange(N + 40), sp), f
def spray(k):
    h, age, M, cv, v, f = trail(k, 900000, .19, 7); d = HN[h]; u = HU[h]; k_ = (u[:, 0] < .25 + .75 * cv) & (v > .6) & (age < .05 + .14 * u[:, 1]); h, age, M, cv, v, d, u = (q[k_] for q in (h, age, M, cv, v, d, u)); p0 = np.array((-.27, 0, .002)) + d * (.018, .034, .003); v0 = (np.c_[d[:, 1] * .24 - .55, d[:, 2] * .26 - .30, np.abs(d[:, 0] * .30 + .80)] * (.55 + .55 * cv)[:, None]) * np.clip(v / 3.5, .2, 1.2)[:, None]; w = np.einsum('ij,ijk->ik', p0, M[:, :3, :3]) + M[:, 3, :3]; dv = np.einsum('ij,ijk->ik', v0, M[:, :3, :3]); w = w + dv * age[:, None]; w[:, 2] -= 4.9 * age ** 2; dv[:, 2] -= 9.8 * age; e = dv * (.0006 + .0022 * u[:, 2])[:, None]; r = (.00022 + .0006 * u[:, 3] ** 3 + .0014 * u[:, 3] ** 24) * (1 - ramp(age / (.05 + .14 * u[:, 1]), .6, 1.)); return w - e, w + e, r
def wake(k):
    h, age, M, cv, v, f = trail(k, 260000, .75, 99); d = HN[h]; u = HU[h]; p0 = np.c_[-.20 - .05 * u[:, 0], np.where(u[:, 1] < .5, -1, 1) * (.030 + .035 * u[:, 2]), np.zeros(len(h))]; w = np.einsum('ij,ijk->ik', p0, M[:, :3, :3]) + M[:, 3, :3]; F0 = k + 40; w[:, :2] += d[:, :2] * (.006 + .05 * age)[:, None]; w[:, 0] += 1.1 * age * np.exp(-age * 2)   # the water in the face moves towards the beach too
    z = map_coordinates(ZT[F0], [(w[:, 0] - xs[0]) / .02, (w[:, 1] - ys[0]) / .02], order=1, mode='nearest'); g = (v > .5) & (u[:, 3] < (1 - age / .75) ** 1.4) & (np.abs(z - w[:, 2]) < .35); w[:, 2] = z + .001; return w[g].astype(np.float32), (.0005 + .0013 * u[g, 0] ** 3) * (1 - ramp(age[g], .5, .75))
# ---- the camera
CK = json.loads(a.get('cam', '{"eye":[[5.35,-0.15,0.86],[5.15,-0.32,0.83],[4.90,-0.45,0.80]],"tgt":[[0.0,0.75,0.42],[0.0,0.88,0.40],[0.0,1.00,0.38]],"f":[26,26.5,27.5],"focus":[3.2,3.3,3.3],"fstop":[11,11,10]}'))
def camera(k):
    t = k / (N - 1); e = .08 * t + .92 * (t * t * (3 - 2 * t)); w = np.array(((1 - e) ** 2, 2 * e * (1 - e), e * e)); m = lambda q: (np.array(q, float).T @ w); s = tv[k]; eye = m(CK['eye']) + np.array((.003 * sn(s, .21), .004 * sn(s, .17, 1.), .003 * sn(s, .26, 2.))); tgt = m(CK['tgt']) + np.array((0, .010 * sn(s, .19), .006 * sn(s, .23, 1.))); d = tgt - eye; return dict(eye=eye.tolist(), tgt=tgt.tolist(), f=float(m(CK['f'])), fstop=float(m(CK['fstop'])), focus=(eye + d / np.linalg.norm(d) * float(m(CK['focus']))).tolist())
def main():
    json.dump([camera(k) for k in range(N)], open(FD + 'cam.json', 'w')); fl = J['flags']
    if 'camonly' in a: return
    for k in film.frames():
        S = K.stage(FD + 'mot.tmp.usdc'); K.bind = lambda p, n: (UsdShade.MaterialBindingAPI.Apply(p), p.CreateRelationship('material:binding', False).SetTargets(['/World/Looks/' + n]))
        def put(prop, m): path, n = prop.split('.', 1); S.OverridePrim(path).CreateAttribute(n, F.Matrix4d, False).Set(m)
        d = ducks(k); ball = d.pop('BALL'); [put(q, m) for q, m in d.items()]; put(BLINK + '.xformOp:transform:m', ball)
        for p, (L, H, ph, sw, h) in fl.items():   # the same thin sheet as kit.slab makes
            Q = P.pennant(L, H, tv[k] * .42, ph, sw) + (0, 0, h); aa, bb = Q.shape[:2]; i, j = np.meshgrid(np.arange(aa - 1), np.arange(bb - 1), indexing='ij'); f = np.stack([i * bb + j, i * bb + j + 1, (i + 1) * bb + j + 1, (i + 1) * bb + j], -1).reshape(-1, 4); v = Q.reshape(-1, 3); n = normals(v, f); g = S.OverridePrim(p + '/f'); g.CreateAttribute('points', F.Point3fArray, False).Set(A3(np.r_[v + n * .00025, v - n * .00025])); g.CreateAttribute('normals', F.Normal3fArray, False).Set(A3(np.r_[n, -n]))
        p0, p1, r = spray(k)
        if len(r): c = UsdGeom.BasisCurves.Define(S, '/World/TailSprayF'); c.CreateTypeAttr('linear'); c.CreatePointsAttr(A3(np.stack([p0, p1], 1).reshape(-1, 3))); c.CreateCurveVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(r), 2, np.int32))); c.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.repeat(r * 2, 2).astype(np.float32))); c.SetWidthsInterpolation('vertex'); K.bind(c.GetPrim(), 'Drop')
        w, r = wake(k)
        if len(r): g = UsdGeom.Points.Define(S, '/World/Wake'); g.CreatePointsAttr(A3(w)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy((r * 2).astype(np.float32))); g.SetWidthsInterpolation('vertex'); K.bind(g.GetPrim(), 'Froth')
        S.GetRootLayer().Save(); K.S = None; del S; os.replace(FD + 'mot.tmp.usdc', FD + 'mot_%04d.usdc' % k)
    print('[m] MOTION OK', flush=True)
if __name__ == '__main__': main()
