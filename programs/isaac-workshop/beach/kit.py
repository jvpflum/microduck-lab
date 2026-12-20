"""USD builders for the beach: materials, rounded shapes, instances and the posable MicroDuck. Runs on Isaac Sim's bundled USD.

Many of these come from ../christmas-sleigh (build_scene.py and more.py)."""
import sys, os, glob, math
L_ = glob.glob(os.path.join(os.environ['BEACH_ISAAC_CACHE'], 'omni.usd.libs-*'))[0]; sys.path.insert(0, L_); os.add_dll_directory(os.path.join(L_, 'bin'))
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt
ROOT = os.environ['BEACH_ROOT']; DUCK = os.environ['BEACH_DUCK_USD']; TEX = os.path.join(ROOT, 'tex').replace('\\', '/'); rng = np.random.default_rng(12); V3 = Gf.Vec3d; F = Sdf.ValueTypeNames; MAT = {}; S = None
def stage(path):
    global S
    if os.path.exists(path): os.remove(path)
    MAT.clear(); S = Usd.Stage.CreateNew(path); UsdGeom.SetStageUpAxis(S, 'Z'); UsdGeom.SetStageMetersPerUnit(S, 1.); W = UsdGeom.Xform.Define(S, '/World'); S.SetDefaultPrim(W.GetPrim()); UsdGeom.Scope.Define(S, '/World/Looks'); return S
# ---- materials
def shader(n, src, sub, inputs):
    m = UsdShade.Material.Define(S, '/World/Looks/' + n); s = UsdShade.Shader.Define(S, '/World/Looks/%s/S' % n); s.SetSourceAsset(src, 'mdl'); s.SetSourceAssetSubIdentifier(sub, 'mdl')
    for k, (t, v) in inputs.items(): q = s.CreateInput(k, t); q.Set(v); (q.GetAttr().SetColorSpace('raw') if t == F.Asset and any(w in v.path for w in ('ripple', 'still', 'holes', 'bubble_nor')) else None)   # slopes, not colours
    o = s.CreateOutput('out', F.Token)
    for x in (m.CreateSurfaceOutput('mdl'), m.CreateVolumeOutput('mdl'), m.CreateDisplacementOutput('mdl')): x.ConnectToSource(o)
    MAT[n] = m; return m
def pbr(n, col=(1, 1, 1), rough=.5, metal=0., dif=None, nor=None, scale=None, bump=1., coat=False, emis=None, ei=0, two=False):
    """scale: tiles per metre by projection; None uses the mesh's own UVs"""
    q = dict(reflection_roughness_constant=(F.Float, float(rough)), metallic_constant=(F.Float, float(metal)))
    if dif: q.update(diffuse_texture=(F.Asset, Sdf.AssetPath('%s/%s.png' % (TEX, dif))), diffuse_tint=(F.Color3f, Gf.Vec3f(*col)), diffuse_color_constant=(F.Color3f, Gf.Vec3f(1, 1, 1)))
    else: q['diffuse_color_constant'] = (F.Color3f, Gf.Vec3f(*col))
    if nor: q.update(normalmap_texture=(F.Asset, Sdf.AssetPath('%s/%s.png' % (TEX, nor))), bump_factor=(F.Float, float(bump)))
    if scale: q.update(project_uvw=(F.Bool, True), world_or_object=(F.Bool, False), texture_scale=(F.Float2, Gf.Vec2f(scale, scale)))
    if coat: q.update(enable_clearcoat=(F.Bool, True), clearcoat_weight=(F.Float, .8), clearcoat_reflection_roughness=(F.Float, .06))
    if emis: q.update(enable_emission=(F.Bool, True), emissive_color=(F.Color3f, Gf.Vec3f(*emis)), emissive_intensity=(F.Float, float(ei)))
    k = 'OmniPBR_ClearCoat' if coat else 'OmniPBR'; return shader(n, k + '.mdl', k, q)
def bind(p, n): UsdShade.MaterialBindingAPI.Apply(p); UsdShade.MaterialBindingAPI(p).Bind(MAT[n], UsdShade.Tokens.strongerThanDescendants)
# ---- transforms
def xf(path, m=None):
    p = UsdGeom.Xform.Define(S, path); p.ClearXformOpOrder()
    if m is not None: p.AddTransformOp(opSuffix='m').Set(m)
    return p
def trs(t, rz=0, s=1, ry=0, rx=0):
    q = Gf.Rotation(V3(1, 0, 0), rx) * Gf.Rotation(V3(0, 1, 0), ry) * Gf.Rotation(V3(0, 0, 1), rz); return Gf.Matrix4d().SetScale(s) * Gf.Matrix4d().SetRotate(q) * Gf.Matrix4d().SetTranslate(V3(*map(float, t)))
def frame(o, x, z):
    """a placement whose x axis follows x and whose z axis is z"""
    z = np.array(z, float); z /= np.linalg.norm(z); x = np.array(x, float); x -= z * x.dot(z); x /= np.linalg.norm(x); y = np.cross(z, x); m = np.eye(4); m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, y, z, o; return Gf.Matrix4d(*m.ravel().tolist())
# ---- meshes
def A3(v): return Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, np.float32))
def mesh(path, v, f, m, n=None, uv=None, uvface=False):
    g = UsdGeom.Mesh.Define(S, path); g.CreatePointsAttr(A3(v)); g.CreateSubdivisionSchemeAttr('none')
    if isinstance(f, np.ndarray): c = np.full(len(f), f.shape[1], np.int32); ix = f.ravel()
    else: c = np.array([len(q) for q in f], np.int32); ix = np.array([i for q in f for i in q], np.int32)
    g.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(ix, np.int32))); g.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(c))
    if n is not None: g.CreateNormalsAttr(A3(n)); g.SetNormalsInterpolation('vertex')
    if uv is not None: UsdGeom.PrimvarsAPI(g).CreatePrimvar('st', F.TexCoord2fArray, 'faceVarying' if uvface else 'vertex').Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uv, np.float32)))
    if m: bind(g.GetPrim(), m)
    return g
def primvar(g, n, v, t=None): v = np.ascontiguousarray(v, np.float32); UsdGeom.PrimvarsAPI(g).CreatePrimvar(n, t or (F.FloatArray if v.ndim == 1 else F.Color3fArray), 'vertex').Set(Vt.FloatArray.FromNumpy(v) if v.ndim == 1 else A3(v))
def normals(v, f):
    v = np.asarray(v, float); n = np.zeros_like(v); t = np.asarray(f); t = t if t.shape[1] == 3 else np.r_[t[:, [0, 1, 2]], t[:, [0, 2, 3]]]; c = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    for i in range(3): n += np.stack([np.bincount(t[:, i], c[:, k], len(v)) for k in range(3)], 1)
    return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)
def grid(path, P, m, uv=None, flip=False, closed=False):
    """a smooth sheet from a (rows, cols, 3) array; closed joins the last column to the first"""
    P = np.asarray(P, float); a, b = P.shape[:2]; c = b if closed else b - 1; i, j = np.meshgrid(np.arange(a - 1), np.arange(c), indexing='ij'); j1 = (j + 1) % b; f = np.stack([i * b + j, i * b + j1, (i + 1) * b + j1, (i + 1) * b + j], -1).reshape(-1, 4); f = f[:, ::-1] if flip else f
    v = P.reshape(-1, 3); return mesh(path, v, f, m, normals(v, f), None if uv is None else np.asarray(uv).reshape(-1, 2))
def slab(path, P, t, m, uv=None):
    """a sheet with thickness t (cloth, leaves, boards)"""
    P = np.asarray(P, float); a, b = P.shape[:2]; i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing='ij'); f = np.stack([i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j], -1).reshape(-1, 4); v = P.reshape(-1, 3); n = normals(v, f); N = a * b
    e = np.r_[np.arange(b), np.arange(1, a) * b + b - 1, (a - 1) * b + np.arange(b - 2, -1, -1), np.arange(a - 2, 0, -1) * b]; e2 = np.roll(e, -1); rim = np.stack([e2, e, e + N, e2 + N], 1)
    u = None if uv is None else np.r_[np.asarray(uv).reshape(-1, 2), np.asarray(uv).reshape(-1, 2)]; return mesh(path, np.r_[v + n * t / 2, v - n * t / 2], np.r_[f, f[:, ::-1] + N, rim], m, np.r_[n, -n], u)
def tube(path, C, r, m, n=20, cap=True, uvl=None):
    C = np.asarray(C, float); r = np.broadcast_to(np.asarray(r, float), (len(C),)); D = np.gradient(C, axis=0); D /= np.linalg.norm(D, axis=1)[:, None] + 1e-12; up = np.array([0, .3, 1.]) if abs(D[0] @ np.array([0, .287, .958])) < .95 else np.array([1., 0, 0]); U = np.zeros_like(C); U[0] = np.cross(D[0], up); U[0] /= np.linalg.norm(U[0])
    for i in range(1, len(C)): q = U[i - 1] - D[i] * (U[i - 1] @ D[i]); U[i] = q / np.linalg.norm(q)
    B = np.cross(D, U); a = np.arange(n + 1) * 2 * math.pi / n; N = U[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]; v = C[:, None] + N * r[:, None, None]; k = len(C); w = n + 1
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; uv = np.dstack(np.broadcast_arrays((np.arange(w) / n)[None, :] * (1 if uvl is None else uvl[0]), L[:, None] * (1 if uvl is None else uvl[1]))).reshape(-1, 2)
    f = [(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j) for i in range(k - 1) for j in range(n)]; V = v.reshape(-1, 3); NN = N.reshape(-1, 3)
    if cap:
        for e, s in ((0, -1), (k - 1, 1)): b = len(V); V = np.r_[V, v[e, :n]]; NN = np.r_[NN, np.repeat(D[e][None] * s, n, 0)]; uv = np.r_[uv, np.zeros((n, 2))]; f.append(tuple(range(b, b + n)) if s > 0 else tuple(range(b + n - 1, b - 1, -1)))
    return mesh(path, V, f, m, NN, uv)
def lathe(path, P, m, c=(0, 0, 0), n=56, uvk=(1, 1)):
    P = np.asarray(P, float); a = np.arange(n + 1) * 2 * math.pi / n; w = n + 1; d = np.gradient(P, axis=0); l = np.hypot(*d.T) + 1e-9; V = np.array([(c[0] + r * math.cos(q), c[1] + r * math.sin(q), c[2] + z) for r, z in P for q in a]); N = np.array([(d[i, 1] / l[i] * math.cos(q), d[i, 1] / l[i] * math.sin(q), -d[i, 0] / l[i]) for i in range(len(P)) for q in a]); L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    return mesh(path, V, np.array([(i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j) for i in range(len(P) - 1) for j in range(n)]), m, N, np.array([(j / n * uvk[0], s * uvk[1]) for s in L for j in range(w)]))
def bev(P, e=.0015):   # round the corners of a lathe profile
    P = [np.array(p, float) for p in P]; o = [P[0]]
    for a, b, c in zip(P, P[1:], P[2:]):
        u, v = a - b, c - b; lu, lv = np.linalg.norm(u), np.linalg.norm(v); k = min(e, .45 * lu, .45 * lv); p, q = b + u / lu * k, b + v / lv * k
        for t in (0, .25, .5, .75, 1): o.append((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q)
    return o + [P[-1]]
def cyl(path, c, r, h, m, r2=None, e=None, n=48): r2 = r if r2 is None else r2; return lathe(path, bev([(1e-5, 0), (r, 0), (r2, h), (1e-5, h)], e or min(.15 * r, .15 * h)), m, c, n)
def rbox(path, c, s, m, r=.003, k=4, uv=False):
    h = np.array(s, float) / 2; r = min(r, .999 * h.min()); q = h - r; c = np.array(c, float); lon = [(a + j / k) * math.pi / 2 for a in range(4) for j in range(k + 1)]; sg = [((1, 1), (-1, 1), (-1, -1), (1, -1))[a] for a in range(4) for j in range(k + 1)]; V = []; N = []
    for top in (1, -1):
        for i in (range(k + 1) if top > 0 else range(k, -1, -1)):
            t = i / k * math.pi / 2
            for l, (sx, sy) in zip(lon, sg): n = np.array((math.sin(t) * math.cos(l), math.sin(t) * math.sin(l), top * math.cos(t))); N.append(n); V.append(c + np.array((sx * q[0], sy * q[1], top * q[2])) + n * r)
    w = len(lon); R = len(V) // w; f = [(i * w + j, (i + 1) * w + j, (i + 1) * w + (j + 1) % w, i * w + (j + 1) % w) for i in range(R - 1) for j in range(w)]
    for top, row in ((1, 0), (-1, R - 1)): e = [row * w + a * (k + 1) for a in range(4)]; f.append(tuple(e if top > 0 else e[::-1]))
    return mesh(path, V, f, m, N)
def beam(path, a, b, w, t, m, r=.002):   # a rounded board from a to b, w wide, t thick
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); z = np.array([0, 0, 1.]) if abs(d[2]) < .9 * L else np.array([1., 0, 0]); z = z - d * (z @ d) / L ** 2; xf(path, frame((a + b) / 2, d, z)); return rbox(path + '/m', (0, 0, 0), (L, w, t), m, r)
def ring(path, c, r, t, m, n=72, k=20, twist=0, col=None):   # torus in the x-y plane
    a = np.arange(n + 1) * 2 * math.pi / n; b = np.arange(k) * 2 * math.pi / k; A, B = np.meshgrid(a, b, indexing='ij'); P = np.dstack([(r + t * np.cos(B)) * np.cos(A), (r + t * np.cos(B)) * np.sin(A), t * np.sin(B)]) + np.array(c); N = np.dstack([np.cos(B) * np.cos(A), np.cos(B) * np.sin(A), np.sin(B)]).reshape(-1, 3); f = np.array([(i * k + j, (i + 1) * k + j, (i + 1) * k + (j + 1) % k, i * k + (j + 1) % k) for i in range(n) for j in range(k)])
    if col is None: return mesh(path, P.reshape(-1, 3), f, m, N)
    xf(path); s = col(np.arange(n * k) // k / n, np.arange(n * k) % k / k)
    for q, mm in enumerate(m): mesh(path + '/s%d' % q, P.reshape(-1, 3), f[s == q], mm, N)
def sph(path, c, r, m, seg=32, bump=0): return lumpball(path, c, r, m, seg, bump)
def lumpball(path, c, r, m, seg=32, bump=0):
    a = np.linspace(1e-4, math.pi - 1e-4, seg // 2 + 1); b = np.arange(seg + 1) * 2 * math.pi / seg; A, B = np.meshgrid(a, b, indexing='ij'); n = np.dstack([np.sin(A) * np.cos(B), np.sin(A) * np.sin(B), np.cos(A)]); s = np.asarray(r, float) * np.ones(3); R = 1 + bump * np.sin(3 * n[..., 0] + 2 * n[..., 1] + 1) * np.cos(4 * n[..., 2]) if bump else 1; P = n * (R if np.isscalar(R) else R[..., None]) * s + np.array(c)
    N = n / s; N /= np.linalg.norm(N, axis=2)[..., None]; w = seg + 1; f = np.array([(i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1) for i in range(seg // 2) for j in range(seg)]); return mesh(path, P.reshape(-1, 3), f, m, N.reshape(-1, 3), np.dstack([B / 2 / math.pi, A / math.pi]).reshape(-1, 2))
def inst(path, protos, pos, idx, scale, ori=None):
    g = UsdGeom.PointInstancer.Define(S, path); rel = g.CreatePrototypesRel(); UsdGeom.Scope.Define(S, path + '/P')
    for i, f in enumerate(protos): f(path + '/P/p%d' % i); rel.AddTarget(path + '/P/p%d' % i)
    sc = np.asarray(scale, np.float32); sc = np.repeat(sc[:, None], 3, 1) if sc.ndim == 1 else sc; g.CreatePositionsAttr(A3(pos)); g.CreateProtoIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(idx, np.int32))); g.CreateScalesAttr(A3(sc))
    if ori is not None: g.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(*map(float, q)) for q in ori]))
    return g
def rq(n, r=rng): q = r.normal(size=(n, 4)); return q / np.linalg.norm(q, axis=1)[:, None]
def qz(a): a = np.asarray(a) / 2; return np.c_[np.cos(a), 0 * a, 0 * a, np.sin(a)]
def strands(path, P0, D, L, m, w=.0005, curl=0.):
    P0, D = np.asarray(P0, float), np.asarray(D, float); n = len(P0); L = np.broadcast_to(np.asarray(L, float), (n,))[:, None]; D = D / np.linalg.norm(D, axis=1)[:, None]; dn = np.array([0, 0, -1.]) * curl; P = np.stack([P0, P0 + D * L * .35 + dn * L * .04, P0 + D * L * .7 + dn * L * .22, P0 + D * L + dn * L * .62], 1)
    g = UsdGeom.BasisCurves.Define(S, path); g.CreateTypeAttr('linear'); g.CreatePointsAttr(A3(P.reshape(-1, 3))); g.CreateCurveVertexCountsAttr(Vt.IntArray([4] * n)); g.CreateWidthsAttr(Vt.FloatArray.FromNumpy(np.tile(np.array([w, w * .9, w * .6, w * .12], np.float32), n))); g.SetWidthsInterpolation('vertex'); bind(g.GetPrim(), m)
# ---- the duck
JOINTS = {}   # path of each duck -> its joints: link, rest placement, direction of turning. A film turns them frame by frame
BODY = dict(white=((.86, .86, .84), (1, .42, .01)), teal=((.02, .45, .45), (1, .25, .02)), purple=((.32, .14, .60), (1, .50, .02)), green=((.02, .30, .16), (1, .50, .02)), navy=((.02, .05, .17), (1, .50, .02)), yellow=((.95, .60, .05), (1, .22, .02)), coral=((.86, .16, .10), (1, .58, .06)))
def duck(path, m, pose, color):
    """Reference the MicroDuck, turn its joints to `pose` (radians) and paint it. Returns a function that fixes a prop to a link, given in the standing robot's own frame."""
    xf(path, m); r = UsdGeom.Xform.Define(S, path + '/R'); r.GetPrim().GetReferences().AddReference(DUCK.replace('\\', '/'), '/microduck')
    while True:
        I = [p for p in Usd.PrimRange(r.GetPrim()) if p.IsInstance()]
        if not I: break
        for p in I: p.SetInstanceable(False)
    tr = S.GetPrimAtPath(path + '/R/Geometry/trunk_base'); c = UsdGeom.XformCache(); base = c.GetLocalToWorldTransform(tr).GetInverse(); body = {}
    for p in Usd.PrimRange(r.GetPrim()):
        if 'Joint' in p.GetTypeName() and not p.GetName().startswith('passive'): body[p.GetName()] = p.GetParent()
        if p.HasAttribute('physics:rigidBodyEnabled'): p.GetAttribute('physics:rigidBodyEnabled').Set(False)
    rest = {k: c.GetLocalToWorldTransform(p) * base for k, p in body.items()}; JOINTS[path] = dict(root=np.array(m).tolist(), color=color, pose={k: float(v) for k, v in pose.items()}, links={})
    for k, q in pose.items():
        sgn = rest[k].TransformDir(V3(0, 0, 1)); ref = {'yaw': sgn[2], 'roll': sgn[0]}.get(k.rsplit('_', 1)[-1], -sgn[1]); q = q * (1 if ref > 0 else -1); b = UsdGeom.Xformable(body[k]); l = b.GetLocalTransformation(); JOINTS[path]['links'][k] = (str(body[k].GetPath()), np.array(l).tolist(), 1 if ref > 0 else -1); b.ClearXformOpOrder(); b.AddTransformOp(opSuffix='pose').Set(Gf.Matrix4d().SetRotate(Gf.Rotation(V3(0, 0, 1), math.degrees(q))) * l)
    for p in Usd.PrimRange(r.GetPrim()):
        if p.IsA(UsdGeom.Mesh):
            n = p.GetName()
            if n in ('top_head_shell', 'left_shell', 'right_shell', 'upper_leg_left', 'upper_leg_right', 'hip_l'): bind(p, 'Body_' + color)
            elif n in ('foot_left', 'foot_right', 'ankle_left', 'ankle_right', 'jaw', 'bottom_head_shell', 'jaw_soft', 'soft_mouth_top', 'sole_left', 'sole_right'): bind(p, 'Acc_' + color)
    for p in [p for p in Usd.PrimRange(r.GetPrim()) if 'Joint' in p.GetTypeName()]: p.SetActive(False)
    def fix(link, name, M=Gf.Matrix4d(1)):
        bp = tr if link is None else body[link]; rm = Gf.Matrix4d(1) if link is None else rest[link]; q = '%s/%s' % (bp.GetPath(), name); xf(q, M * rm.GetInverse()); return q + '/i'
    return fix
def soles(path, n=(0, 0, 1)):
    """lowest point of both soles along the direction n"""
    c = UsdGeom.XformCache(); n = np.array(n, float); lo = 1e9
    for p in Usd.PrimRange(S.GetPrimAtPath(path)):
        if p.IsA(UsdGeom.Mesh) and p.GetName() in ('sole_left', 'sole_right'):
            v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get()); M = np.array(c.GetLocalToWorldTransform(p)); lo = min(lo, ((np.c_[v, np.ones(len(v))] @ M)[:, :3] @ n).min())
    return lo
V1 = np.array([-.0358, -.022]); V2_ = np.array([0, -.042])
def ik(tx, tz, foot=0):   # ankle position below the hip -> hip, knee, ankle angles
    l1, l2 = np.hypot(*V1), np.hypot(*V2_); d = min(math.hypot(tx, tz), (l1 + l2) * .995); base = math.atan2(tx, -tz); th = base - math.acos((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d)); kx, kz = l1 * math.sin(th), -l1 * math.cos(th); tx, tz = d * math.sin(base), -d * math.cos(base); a1 = th - math.atan2(V1[0], -V1[1]); a2 = math.atan2(tx - kx, -(tz - kz)) - a1; return a1, a2, -(a1 + a2) + foot
def legs(left, right, yaw=(0, 0), roll=(0, 0)):
    o = {}
    for s, q, y, r in (('left', left, yaw[0], roll[0]), ('right', right, yaw[1], roll[1])): a = ik(*q); o.update({s + '_hip_pitch': a[0], s + '_knee': a[1], s + '_ankle': a[2], s + '_hip_yaw': y, s + '_hip_roll': r})
    return o
def head(neck=-.28, pitch=.28, yaw=0, roll=0): return dict(neck_pitch=neck, head_pitch=pitch, head_yaw=yaw, head_roll=roll)
