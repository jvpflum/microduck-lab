"""Breaking waves on a sloping beach: a 3D FLIP fluid solver on the GPU (NVIDIA Warp).

A paddle at the sea end makes solitary waves (Goring's paddle motion). They travel over shore.bed(), steepen, plunge and
run up the sand. Free surface with a ghost-fluid pressure boundary, periodic along the shore. White water is a second set
of particles: spray flies, foam rides the surface, bubbles rise (after Ihmsen et al. 2012).

python wave.py out=sim\\test dx=.04 T=9 save=4 fps=24
Writes f_####.npz per saved frame: the water surface as a triangle mesh, and the white water."""
import sys, os, time, math
import numpy as np, warp as wp
import shore
a = dict(q.split('=', 1) for q in sys.argv[1:]); out = a.get('out', 'sim'); os.makedirs(out, exist_ok=True)
dx = float(a.get('dx', .04)); T = float(a.get('T', 9.4)); T0 = float(a.get('save', 0)); FPS = float(a.get('fps', 24)); PPC = 2
WAVES = [tuple(map(float, q.split(':'))) for q in a.get('waves', '.20:0,.60:3.9,.28:5.0').split(',')]   # height : start time
X0, X1, Z0, Z1 = -17.0, 4.0, -.88, float(a.get('top', 1.0)); G = 9.81; FLIP = float(a.get('flip', .97))
nx, ny, nz = round((X1 - X0) / dx), round(shore.WY / dx), round((Z1 - Z0) / dx); MD = int(float(a.get('diffuse', 6e6)))
wp.init(); wp.config.quiet = True; D = 'cuda:0'; I3 = wp.vec3i
A3 = wp.array3d(dtype=float); V6 = wp.types.vector(6, float); N6 = wp.types.vector(6, wp.int32)
# ---- bed on the x-y nodes, in grid units
bx = X0 + np.arange(nx + 1) * dx; by = np.arange(ny + 1) * dx - shore.WY / 2
BN = (shore.bed(bx[:, None], by[None]) - Z0) / dx; BED = wp.array(BN.astype(np.float32), dtype=float, device=D)

@wp.func
def bedz(B: wp.array2d(dtype=float), x: float, y: float, nx: int, ny: int):
    yy = y - wp.floor(y / float(ny)) * float(ny); xx = wp.clamp(x, 0., float(nx) - .001); i = int(xx); j = wp.min(int(yy), ny - 1); f = xx - float(i); g = yy - float(j)
    return (B[i, j] * (1. - g) + B[i, j + 1] * g) * (1. - f) + (B[i + 1, j] * (1. - g) + B[i + 1, j + 1] * g) * f
@wp.func
def wr(j: int, n: int):
    if j < 0: return j + n
    if j >= n: return j - n
    return j
@wp.func
def samp(F: A3, p: wp.vec3, ox: float, oy: float, oz: float, ny: int, mx: int, mz: int):   # trilinear, periodic in y
    x = wp.clamp(p[0] - ox, 0., float(mx) - 1.001); z = wp.clamp(p[2] - oz, 0., float(mz) - 1.001); y = p[1] - oy
    fy = wp.floor(y); i = int(x); k = int(z); j = wr(int(fy), ny); j1 = wr(j + 1, ny); a = x - float(i); b = y - fy; c = z - float(k)
    return ((F[i, j, k] * (1. - a) + F[i + 1, j, k] * a) * (1. - b) + (F[i, j1, k] * (1. - a) + F[i + 1, j1, k] * a) * b) * (1. - c) + ((F[i, j, k + 1] * (1. - a) + F[i + 1, j, k + 1] * a) * (1. - b) + (F[i, j1, k + 1] * (1. - a) + F[i + 1, j1, k + 1] * a) * b) * c
@wp.func
def vel(U: A3, V: A3, W: A3, p: wp.vec3, nx: int, ny: int, nz: int):
    return wp.vec3(samp(U, p, 0., .5, .5, ny, nx + 1, nz), samp(V, p, .5, 0., .5, ny, nx, nz), samp(W, p, .5, .5, 0., ny, nx, nz + 1))
@wp.func
def wrapp(p: wp.vec3, ny: int):
    return wp.vec3(p[0], p[1] - wp.floor(p[1] / float(ny)) * float(ny), p[2])

@wp.kernel
def keys(P: wp.array(dtype=wp.vec3), K: wp.array(dtype=wp.int32), I: wp.array(dtype=wp.int32), ny: int, nz: int):
    t = wp.tid(); p = P[t]; K[t] = (int(p[0]) * ny + wp.min(int(p[1]), ny - 1)) * nz + int(p[2]); I[t] = t
@wp.kernel
def gather(S: wp.array(dtype=wp.vec3), I: wp.array(dtype=wp.int32), R: wp.array(dtype=wp.vec3)):
    t = wp.tid(); R[t] = S[I[t]]
@wp.func
def splat(F: A3, M: A3, p: wp.vec3, ox: float, oy: float, oz: float, ny: int, mx: int, mz: int, q: float):
    x = p[0] - ox; y = p[1] - oy; z = p[2] - oz; fx = wp.floor(x); fy = wp.floor(y); fz = wp.floor(z); i = int(fx); j = int(fy); k = int(fz); a = x - fx; b = y - fy; c = z - fz
    for di in range(2):
        for dk in range(2):
            ii = i + di; kk = k + dk
            if ii < 0 or ii >= mx or kk < 0 or kk >= mz: continue
            wik = wp.where(di == 0, 1. - a, a) * wp.where(dk == 0, 1. - c, c)
            for dj in range(2):
                w = wik * wp.where(dj == 0, 1. - b, b); jj = wr(j + dj, ny); wp.atomic_add(F, ii, jj, kk, w * q); wp.atomic_add(M, ii, jj, kk, w)
@wp.kernel
def p2g(P: wp.array(dtype=wp.vec3), Q: wp.array(dtype=wp.vec3), U: A3, V: A3, W: A3, MU: A3, MV: A3, MW: A3, C: wp.array3d(dtype=wp.int32), nx: int, ny: int, nz: int):
    t = wp.tid(); p = P[t]; q = Q[t]
    splat(U, MU, p, 0., .5, .5, ny, nx + 1, nz, q[0]); splat(V, MV, p, .5, 0., .5, ny, nx, nz, q[1]); splat(W, MW, p, .5, .5, 0., ny, nx, nz + 1, q[2])
    wp.atomic_add(C, int(p[0]), wp.min(int(p[1]), ny - 1), int(p[2]), 1)
@wp.kernel
def norm(F: A3, M: A3):
    i, j, k = wp.tid()
    if M[i, j, k] > 1.e-6: F[i, j, k] = F[i, j, k] / M[i, j, k]
@wp.kernel
def surfcells(C: wp.array3d(dtype=wp.int32), B: wp.array2d(dtype=float), N: wp.array3d(dtype=wp.int32), PHI: A3, nx: int, ny: int, nz: int):
    i, j, k = wp.tid(); full = int(1)
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                ii = wp.clamp(i + di, 0, nx - 1); jj = wr(j + dj, ny); kk = wp.clamp(k + dk, 0, nz - 1)
                if C[ii, jj, kk] == 0 and float(kk) + .5 > bedz(B, float(ii) + .5, float(jj) + .5, nx, ny): full = 0
    b = bedz(B, float(i) + .5, float(j) + .5, nx, ny); N[i, j, k] = full; PHI[i, j, k] = wp.where(full == 1, -3., 3.)
    if C[i, j, k] == 0 and float(k) + 1. > b and float(k) < b + .6 and k + 1 < nz:      # a thin empty slot under water is not a bubble
        if C[i, j, k + 1] > 0: PHI[i, j, k] = -.5
@wp.kernel
def phik(P: wp.array(dtype=wp.vec3), N: wp.array3d(dtype=wp.int32), PHI: A3, nx: int, ny: int, nz: int):
    p = P[wp.tid()]; i = int(p[0]); j = wp.min(int(p[1]), ny - 1); k = int(p[2])
    if N[i, j, k] == 1: return
    for di in range(-1, 2):
        for dj in range(-1, 2):
            for dk in range(-1, 2):
                ii = i + di; kk = k + dk
                if ii < 0 or ii >= nx or kk < 0 or kk >= nz: continue
                d = wp.length(p - wp.vec3(float(ii) + .5, float(j + dj) + .5, float(kk) + .5)) - .62
                wp.atomic_min(PHI, ii, wr(j + dj, ny), kk, d)
@wp.kernel
def weights(B: wp.array2d(dtype=float), WU: A3, WV: A3, WW: A3, nx: int, ny: int, nz: int):   # open share of each cell face
    i, j, k = wp.tid(); z = float(k); c = z + 1. - bedz(B, float(i) + .5, float(j) + .5, nx, ny)   # cells that are nearly all sand count as sand, or water leaks into them
    if k < nz and j < ny: WU[i, j, k] = wp.clamp(z + 1. - bedz(B, float(i), float(j) + .5, nx, ny), 0., 1.) * wp.where(i == nx or i == 0 or c < .12 or z + 1. - bedz(B, float(i) - .5, float(j) + .5, nx, ny) < .12, 0., 1.)
    if k < nz and i < nx and j < ny: WV[i, j, k] = wp.clamp(z + 1. - bedz(B, float(i) + .5, float(j), nx, ny), 0., 1.) * wp.where(c < .12 or z + 1. - bedz(B, float(i) + .5, float(j) - .5, nx, ny) < .12, 0., 1.)
    if i < nx and j < ny: WW[i, j, k] = wp.clamp((z - bedz(B, float(i) + .5, float(j) + .5, nx, ny)) * 5., 0., 1.)
@wp.kernel
def mark(C: wp.array3d(dtype=wp.int32), WU: A3, WV: A3, WW: A3, PHI: A3, F: wp.array(dtype=wp.int32), ny: int, nz: int, ip: int):
    i, j, k = wp.tid(); s = WU[i, j, k] + WU[i + 1, j, k] + WV[i, j, k] + WV[i, wr(j + 1, ny), k] + WW[i, j, k] + WW[i, j, k + 1]
    F[(i * ny + j) * nz + k] = wp.where((C[i, j, k] > 0 or PHI[i, j, k] < -.05) and s > .01 and i >= ip, 1, 0)
@wp.kernel
def compact(F: wp.array(dtype=wp.int32), S: wp.array(dtype=wp.int32), L: wp.array(dtype=I3), ny: int, nz: int):
    t = wp.tid()
    if F[t] == 1: i = t / (ny * nz); r = t - i * ny * nz; j = r / nz; L[S[t]] = I3(i, j, r - j * nz)
@wp.func
def face(w: float, n: int, pc: float, pn: float, F: wp.array(dtype=wp.int32)):   # what one face adds to the diagonal
    if F[n] == 1: return w
    return w / wp.clamp(pc / wp.min(pc - pn, -1.e-4), .15, 1.)
@wp.kernel
def build(L: wp.array(dtype=I3), F: wp.array(dtype=wp.int32), S: wp.array(dtype=wp.int32), PHI: A3, U: A3, V: A3, W: A3, WU: A3, WV: A3, WW: A3, P3: A3, UP: wp.array(dtype=float), ip: int,
          NB: wp.array(dtype=N6), CF: wp.array(dtype=V6), DG: wp.array(dtype=float), R: wp.array(dtype=float), X: wp.array(dtype=float), nx: int, ny: int, nz: int):
    t = wp.tid(); c = L[t]; i = c[0]; j = c[1]; k = c[2]; j1 = wr(j + 1, ny); j0 = wr(j - 1, ny); s = ny * nz; b = (i * ny + j) * nz + k; pc = wp.min(PHI[i, j, k], -.05)
    w = V6(WU[i, j, k], WU[i + 1, j, k], WV[i, j, k], WV[i, j1, k], WW[i, j, k], WW[i, j, k + 1]); ul = U[i, j, k] * w[0]
    if i <= ip: w[0] = 0.; ul = UP[j]
    n = N6(wp.max(b - s, 0), wp.min(b + s, nx * s - 1), (i * ny + j0) * nz + k, (i * ny + j1) * nz + k, wp.max(b - 1, 0), wp.min(b + 1, nx * s - 1))
    q = V6(PHI[wp.max(i - 1, 0), j, k], PHI[wp.min(i + 1, nx - 1), j, k], PHI[i, j0, k], PHI[i, j1, k], PHI[i, j, wp.max(k - 1, 0)], PHI[i, j, wp.min(k + 1, nz - 1)]); d = float(0.); co = V6(); nb = N6()
    for m in range(6):
        if w[m] > 0.:
            d += face(w[m], n[m], pc, q[m], F)
            if F[n[m]] == 1: co[m] = w[m]; nb[m] = S[n[m]]
    NB[t] = nb; CF[t] = co; DG[t] = wp.max(d, 1.e-3); X[t] = P3[i, j, k]
    R[t] = -(U[i + 1, j, k] * w[1] - ul + V[i, j1, k] * w[3] - V[i, j, k] * w[2] + W[i, j, k + 1] * w[5] - W[i, j, k] * w[4])
@wp.kernel
def Amul(NB: wp.array(dtype=N6), CF: wp.array(dtype=V6), DG: wp.array(dtype=float), X: wp.array(dtype=float), Y: wp.array(dtype=float)):
    t = wp.tid(); n = NB[t]; c = CF[t]; s = DG[t] * X[t]
    for m in range(6):
        if c[m] > 0.: s -= c[m] * X[n[m]]
    Y[t] = s
@wp.kernel
def cgstep(X: wp.array(dtype=float), R: wp.array(dtype=float), Z: wp.array(dtype=float), Pd: wp.array(dtype=float), Ap: wp.array(dtype=float), DG: wp.array(dtype=float), al: float):
    t = wp.tid(); X[t] += al * Pd[t]; R[t] -= al * Ap[t]; Z[t] = R[t] / DG[t]
@wp.kernel
def cgdir(Z: wp.array(dtype=float), Pd: wp.array(dtype=float), be: float):
    t = wp.tid(); Pd[t] = Z[t] + be * Pd[t]
@wp.kernel
def putp(L: wp.array(dtype=I3), X: wp.array(dtype=float), P3: A3):
    t = wp.tid(); c = L[t]; P3[c[0], c[1], c[2]] = X[t]
@wp.func
def pd(F: wp.array(dtype=wp.int32), P3: A3, PHI: A3, i0: int, j0: int, k0: int, i1: int, j1: int, k1: int, ny: int, nz: int):   # pressure step over a face
    a = F[(i0 * ny + j0) * nz + k0]; b = F[(i1 * ny + j1) * nz + k1]
    if a == 1 and b == 1: return P3[i1, j1, k1] - P3[i0, j0, k0]
    if a == 1: c = wp.min(PHI[i0, j0, k0], -.05); return -P3[i0, j0, k0] / wp.clamp(c / wp.min(c - PHI[i1, j1, k1], -1.e-4), .15, 1.)
    if b == 1: c = wp.min(PHI[i1, j1, k1], -.05); return P3[i1, j1, k1] / wp.clamp(c / wp.min(c - PHI[i0, j0, k0], -1.e-4), .15, 1.)
    return 1.e9
@wp.kernel
def project(F: wp.array(dtype=wp.int32), P3: A3, PHI: A3, U: A3, V: A3, W: A3, MU: A3, MV: A3, MW: A3, WU: A3, WV: A3, WW: A3, UP: wp.array(dtype=float), ip: int, nx: int, ny: int, nz: int):
    i, j, k = wp.tid()
    if k < nz:
        MU[i, j, k] = 0.
        if i <= ip: U[i, j, k] = UP[wp.min(j, ny - 1)]; MU[i, j, k] = 1.
        elif i < nx and WU[i, j, k] > 0.:
            g = pd(F, P3, PHI, i - 1, j, k, i, j, k, ny, nz)
            if g < 1.e8: U[i, j, k] -= g; MU[i, j, k] = 1.
    if k < nz and i < nx:
        MV[i, j, k] = 0.
        if WV[i, j, k] > 0.:
            g = pd(F, P3, PHI, i, wr(j - 1, ny), k, i, j, k, ny, nz)
            if g < 1.e8: V[i, j, k] -= g; MV[i, j, k] = 1.
    if i < nx:
        MW[i, j, k] = 0.
        if k > 0 and k < nz and WW[i, j, k] > 0.:
            g = pd(F, P3, PHI, i, j, k - 1, i, j, k, ny, nz)
            if g < 1.e8: W[i, j, k] -= g; MW[i, j, k] = 1.
@wp.kernel
def extrap(F: A3, M: A3, E: A3, F2: A3, M2: A3, E2: A3, ny: int, mx: int, mz: int):   # carry values one cell outwards (E rides along)
    i, j, k = wp.tid(); F2[i, j, k] = F[i, j, k]; M2[i, j, k] = M[i, j, k]; E2[i, j, k] = E[i, j, k]
    if M[i, j, k] > 0.: return
    s = float(0.); e = float(0.); n = float(0.)
    for m in range(6):
        ii = i + wp.where(m == 0, 1, 0) - wp.where(m == 1, 1, 0); jj = wr(j + wp.where(m == 2, 1, 0) - wp.where(m == 3, 1, 0), ny); kk = k + wp.where(m == 4, 1, 0) - wp.where(m == 5, 1, 0)
        if ii < 0 or ii >= mx or kk < 0 or kk >= mz: continue
        if M[ii, jj, kk] > 0.: s += F[ii, jj, kk]; e += E[ii, jj, kk]; n += 1.
    if n > 0.: F2[i, j, k] = s / n; E2[i, j, k] = e / n; M2[i, j, k] = 1.
    else: F2[i, j, k] = 0.; E2[i, j, k] = 0.
@wp.kernel
def diff(U: A3, E: A3): i, j, k = wp.tid(); E[i, j, k] = U[i, j, k] - E[i, j, k]
@wp.kernel
def addg(W: A3, g: float): i, j, k = wp.tid(); W[i, j, k] -= g
@wp.func
def keepin(p: wp.vec3, B: wp.array2d(dtype=float), xp: float, nx: int, ny: int, nz: int):
    x = wp.clamp(p[0], xp + .01, float(nx) - .01); q = wrapp(wp.vec3(x, p[1], p[2]), ny); return wp.vec3(q[0], q[1], wp.clamp(q[2], bedz(B, q[0], q[1], nx, ny) + .04, float(nz) - .01))
@wp.kernel
def g2p(P: wp.array(dtype=wp.vec3), Q: wp.array(dtype=wp.vec3), U: A3, V: A3, W: A3, EU: A3, EV: A3, EW: A3, PHI: A3, B: wp.array2d(dtype=float), dt: float, dx: float, flip: float, xp: float, nx: int, ny: int, nz: int,
        DP: wp.array(dtype=wp.vec3), DQ: wp.array(dtype=wp.vec3), DL: wp.array(dtype=wp.vec2), cnt: wp.array(dtype=wp.int32), md: int, rate: float, seed: int, vm: wp.array(dtype=float)):
    t = wp.tid(); p = P[t]; q = Q[t]; u = vel(U, V, W, p, nx, ny, nz); e = vel(EU, EV, EW, p, nx, ny, nz); f = q + e; ta = wp.length(f - u); v = u * (1. - flip) + f * flip
    h = p[2] - bedz(B, p[0], p[1], nx, ny)
    if h < 1.5: sp = wp.length(v); v = v * (1. / (1. + .012 * sp * dt / dx))      # the sand drags on thin water
    s = dt / dx; m = keepin(p + u * (.5 * s), B, xp, nx, ny, nz); um = vel(U, V, W, m, nx, ny, nz); r = keepin(p + um * s, B, xp, nx, ny, nz)
    ph = samp(PHI, p, .5, .5, .5, ny, nx, nz); sp2 = wp.length_sq(v)
    if t % 16 == 0: wp.atomic_max(vm, 0, wp.sqrt(sp2))
    if ph > -2.6 and samp(PHI, p + wp.vec3(0., 0., 3.5), .5, .5, .5, ny, nx, nz) > 1. and p[0] > xp + 60. * (.02 / dx):     # white water: rough motion near the surface traps air
        pot = wp.clamp((ta - .25) / 1.2, 0., 1.) * wp.clamp((sp2 - .5) / 5., 0., 1.); st = wp.rand_init(seed, t)
        if wp.randf(st) < pot * rate * dt:
            for c in range(3):
                n = wp.atomic_add(cnt, 0, 1) % md; DP[n] = wrapp(p + wp.vec3(wp.randf(st) - .5, wp.randf(st) - .5, wp.randf(st) - .5), ny); DQ[n] = v + wp.vec3(wp.randn(st), wp.randn(st), wp.randn(st)) * .12
                DL[n] = wp.vec2(1.2 + 7. * wp.randf(st) * wp.randf(st) * (.4 + pot), wp.randf(st))
    P[t] = r; Q[t] = v
@wp.kernel
def white(DP: wp.array(dtype=wp.vec3), DQ: wp.array(dtype=wp.vec3), DL: wp.array(dtype=wp.vec2), U: A3, V: A3, W: A3, PHI: A3, B: wp.array2d(dtype=float), dt: float, dx: float, xp: float, nx: int, ny: int, nz: int):
    t = wp.tid(); l = DL[t]
    if l[0] <= 0.: return
    p = DP[t]; q = DQ[t]; ph = samp(PHI, p, .5, .5, .5, ny, nx, nz); u = vel(U, V, W, p, nx, ny, nz); h = p[2] - bedz(B, p[0], p[1], nx, ny)
    if ph > .55:    # spray
        q = q * (1. - .35 * dt) + wp.vec3(0., 0., -9.81 * dt); life = l[0] - dt * .3
        if h < .1: life = 0.
    elif ph > -.6: q = u; q = wp.vec3(u[0], u[1], u[2] - ph * .25 * dx / wp.max(dt, 1.e-3) * .2); life = l[0] - dt   # foam
    else: q = u + wp.vec3(0., 0., .18 + .22 * l[1]); life = l[0] - dt * .15                                       # bubbles
    DP[t] = keepin(p + q * (dt / dx), B, xp, nx, ny, nz); DQ[t] = q; DL[t] = wp.vec2(life, l[1])
# ---- the surface mesh: smoothed average-position level set (Zhu and Bridson) on a finer grid
R_ = float(a.get('mesh', 1.34)); sx0 = round((-11.4 - X0) / dx)
mx, my, mz = int((nx - sx0) * R_), round(ny * R_), int(nz * R_); RY = my / ny
@wp.kernel
def lsplat(P: wp.array(dtype=wp.vec3), N: wp.array3d(dtype=wp.int32), SX: wp.array3d(dtype=wp.vec3), SW: A3, x0: float, r: float, ry: float, mx: int, my: int, mz: int, h: float, ny: int):
    p = P[wp.tid()]
    if p[0] < x0 - 3. or N[int(p[0]), wp.min(int(p[1]), ny - 1), int(p[2])] == 1: return
    q = wp.vec3((p[0] - x0) * r, p[1] * ry, p[2] * r); n = int(wp.ceil(h)); i = int(wp.floor(q[0] + .5)); j = int(wp.floor(q[1] + .5)); k = int(wp.floor(q[2] + .5))
    for ii in range(i - n, i + n + 1):
        for jj in range(j - n, j + n + 1):
            for kk in range(k - n, k + n + 1):
                if ii < 0 or ii > mx or kk < 0 or kk > mz: continue
                c = wp.vec3(float(ii), float(jj), float(kk)); s = wp.length_sq(q - c) / (h * h)
                if s < 1.: w = (1. - s) * (1. - s) * (1. - s); J = wr(jj, my); wp.atomic_add(SX, ii, J, kk, (q - c) * w); wp.atomic_add(SW, ii, J, kk, w)
@wp.kernel
def lphi(SX: wp.array3d(dtype=wp.vec3), SW: A3, N: wp.array3d(dtype=wp.int32), O: A3, x0: float, r: float, ry: float, nx: int, ny: int, nz: int, rad: float):
    i, j, k = wp.tid(); w = SW[i, j, k]; ci = wp.clamp(int(float(i) / r + x0), 0, nx - 1); cj = wr(int(float(j) / ry), ny); ck = wp.clamp(int(float(k) / r), 0, nz - 1)
    if N[ci, cj, ck] == 1: O[i, j, k] = -rad * 1.5
    elif w > 1.e-3: O[i, j, k] = wp.length(SX[i, j, k] / w) - rad
    else: O[i, j, k] = rad
@wp.kernel
def under(O: A3, B: wp.array2d(dtype=float), x0: float, r: float, ry: float, nx: int, ny: int, nz: int):    # carry the water down into the sand, so it has no underside
    i, j = wp.tid(); b = bedz(B, float(i) / r + x0, float(j) / ry, nx, ny) * r; k = wp.min(int(wp.ceil(b + .6)), nz - 1); v = wp.min(O[i, j, k], O[i, j, wp.min(k + 1, nz - 1)])
    for m in range(k): O[i, j, m] = v
@wp.kernel
def smooth(O: A3, Q: A3, my: int, mx: int, mz: int):
    i, j, k = wp.tid(); s = 0.
    if i == 0 or i == mx or k == 0 or k == mz: Q[i, j, k] = O[i, j, k]; return
    s = O[i - 1, j, k] + O[i + 1, j, k] + O[i, wr(j - 1, my), k] + O[i, wr(j + 1, my), k] + O[i, j, k - 1] + O[i, j, k + 1]; Q[i, j, k] = .4 * O[i, j, k] + .1 * s
@wp.kernel
def wrapy(O: A3, Q: A3, my: int): i, j, k = wp.tid(); Q[i, j, k] = O[i, wr(j, my), k]
@wp.kernel
def meshvel(X: wp.array(dtype=wp.vec3), U: A3, V: A3, W: A3, O: wp.array(dtype=wp.vec3), x0: float, r: float, ry: float, nx: int, ny: int, nz: int):
    t = wp.tid(); q = X[t]; O[t] = vel(U, V, W, wrapp(wp.vec3(q[0] / r + x0, q[1] / ry, q[2] / r), ny), nx, ny, nz)
MC = None
def surface(f, t):
    global MC
    SX = wp.zeros((mx + 1, my, mz + 1), dtype=wp.vec3, device=D); SW = wp.zeros((mx + 1, my, mz + 1), dtype=float, device=D); O = wp.zeros_like(SW); Q = wp.zeros_like(SW); h = 2.0 * R_
    wp.launch(lsplat, NP, [P, NF, SX, SW, float(sx0), R_, RY, mx, my, mz, h, ny], device=D); rad = .95 * R_ * .6
    wp.launch(lphi, O.shape, [SX, SW, NF, O, float(sx0), R_, RY, nx, ny, nz, rad], device=D); del SX, SW
    wp.launch(under, (mx + 1, my), [O, BED, float(sx0), R_, RY, nx, ny, mz + 1], device=D)
    for _ in range(int(a.get('smooth', 4))): wp.launch(smooth, O.shape, [O, Q, my, mx, mz], device=D); O, Q = Q, O
    wp.launch(under, (mx + 1, my), [O, BED, float(sx0), R_, RY, nx, ny, mz + 1], device=D); del Q
    E = wp.zeros((mx + 1, my + 1, mz + 1), dtype=float, device=D); wp.launch(wrapy, E.shape, [O, E, my], device=D)
    if MC is None: MC = wp.MarchingCubes(mx + 1, my + 1, mz + 1, device=D)
    MC.surface(E, 0.); VV = wp.zeros(len(MC.verts), dtype=wp.vec3, device=D); wp.launch(meshvel, len(VV), [MC.verts, U, V, W, VV, float(sx0), R_, RY, nx, ny, nz], device=D)
    v = MC.verts.numpy(); v = np.c_[X0 + (v[:, 0] / R_ + sx0) * dx, v[:, 1] / RY * dx - shore.WY / 2, Z0 + v[:, 2] / R_ * dx].astype(np.float32); F_ = MC.indices.numpy().reshape(-1, 3)
    n = min(int(CN.numpy()[0]), MD); dl = DL[:n].numpy(); ok = dl[:, 0] > 0; dp = DP[:n].numpy()[ok] if n else np.zeros((0, 3), np.float32); wp.launch(phiat, MD, [DP, PHI, PH, nx, ny, nz], device=D); ph = PH[:n].numpy()[ok]
    dp = np.c_[X0 + dp[:, 0] * dx, dp[:, 1] * dx - shore.WY / 2, Z0 + dp[:, 2] * dx].astype(np.float32)
    if 'film' in a:   # for a film: every frame is kept, so the numbers are packed (0.25 mm steps), and each drop keeps the number of its slot, so it can be followed from frame to frame
        pk = lambda p: np.round((p - (-4., 0., 0.)) / 4e-4).clip(-32767, 32767).astype(np.int16); tmp = os.path.join(out, 'f_%04d.tmp' % f)
        with open(tmp, 'wb') as fh: np.savez(fh, t=t, v=pk(v), f=F_, vel=VV.numpy().astype(np.float16), wp=pk(dp), wl=dl[ok].astype(np.float16), wphi=ph.astype(np.float16), wv=DQ[:n].numpy()[ok].astype(np.float16), wid=np.nonzero(ok)[0].astype(np.int32), dx=dx)
        os.replace(tmp, os.path.join(out, 'f_%04d.npz' % f)); return len(v), len(dp)
    np.savez(os.path.join(out, 'f_%04d.npz' % f), t=t, v=v, f=F_, vel=VV.numpy().astype(np.float16), wp=dp, wl=dl[ok].astype(np.float16), wphi=ph.astype(np.float16), wv=DQ.numpy()[:n][ok].astype(np.float16), dx=dx)
    return len(v), len(dp)
@wp.kernel
def phiat(P: wp.array(dtype=wp.vec3), PHI: A3, O: wp.array(dtype=float), nx: int, ny: int, nz: int): t = wp.tid(); O[t] = samp(PHI, P[t], .5, .5, .5, ny, nx, nz)
# ---- the paddle
def paddle():
    dt = 1 / 2000; n = int((T + 1) / dt); x = np.zeros(n)
    for H, t0 in WAVES:
        k = math.sqrt(3 * H / (4 * shore.DEPTH ** 3)); c = math.sqrt(G * (shore.DEPTH + H)); tf = 3.8 / (k * c); y = 0.
        for i in range(n):
            s = i * dt - t0 - tf
            for _ in range(4): y = H / (k * shore.DEPTH) * math.tanh(k * (c * s - y))
            x[i] += (y + H / (k * shore.DEPTH))
    x -= x[0]; return np.arange(n) * dt, x
PT, PX = paddle(); TALL, LATE = shore.swell((np.arange(ny) + .5) * dx - shore.WY / 2); print('[w] grid', nx, ny, nz, 'paddle travel %.2f m' % PX[-1], flush=True)
# ---- fill
rs = np.random.default_rng(1); g = (np.arange(PPC) + .5) / PPC; ci, ck = np.meshgrid(np.arange(nx), np.arange(nz), indexing='ij'); zmax = -Z0 / dx; L_ = []
for j in range(ny):
    b = BN[:-1, j][:, None]; ok = (ck + 1 > b - .2) & (ck < zmax) & (ci >= 1); c = np.c_[ci[ok], np.full(ok.sum(), j), ck[ok]].astype(np.float32); o = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    q = (c[:, None] + o[None] + (rs.random((len(c), 8, 3), dtype=np.float32) - .5) * .42).reshape(-1, 3).astype(np.float32); q[:, 1] = np.clip(q[:, 1], 0, ny - .001); bz = np.interp(q[:, 0], np.arange(nx + 1), BN[:, j]); L_.append(q[(q[:, 2] > bz + .04) & (q[:, 2] < zmax)])
pp = np.concatenate(L_); del L_; NP = len(pp); print('[w] particles %.1f M' % (NP / 1e6), flush=True)
P = wp.array(pp, dtype=wp.vec3, device=D); Q = wp.zeros(NP, dtype=wp.vec3, device=D); del pp
z3 = lambda t=float: wp.zeros((nx + 1, ny, nz + 1), dtype=t, device=D); U, V, W, MU, MV, MW, EU, EV, EW, T1, T2, T3, WU, WV, WW, P3, PHI = [z3() for _ in range(17)]; CC = z3(wp.int32); NF = z3(wp.int32)
NC = nx * ny * nz; FL = wp.zeros(NC, dtype=wp.int32, device=D); SC = wp.zeros(NC, dtype=wp.int32, device=D)
DP = wp.zeros(MD, dtype=wp.vec3, device=D); DQ = wp.zeros(MD, dtype=wp.vec3, device=D); DL = wp.zeros(MD, dtype=wp.vec2, device=D); PH = wp.zeros(MD, dtype=float, device=D); CN = wp.zeros(1, dtype=wp.int32, device=D); VM = wp.zeros(1, dtype=float, device=D)
wp.launch(weights, (nx + 1, ny, nz + 1), [BED, WU, WV, WW, nx, ny, nz], device=D)
MF = int(NP / 8 * 1.6); LC = wp.zeros(MF, dtype=I3, device=D); NB = wp.zeros(MF, dtype=N6, device=D); CF = wp.zeros(MF, dtype=V6, device=D); DG, RR, XX, ZZ, PP_, AP = [wp.zeros(MF, dtype=float, device=D) for _ in range(6)]
def sort():
    global P, Q
    K = wp.zeros(2 * NP, dtype=wp.int32, device=D); I = wp.zeros(2 * NP, dtype=wp.int32, device=D); wp.launch(keys, NP, [P, K, I, ny, nz], device=D); wp.utils.radix_sort_pairs(K, I, NP); del K
    R = wp.zeros(NP, dtype=wp.vec3, device=D); wp.launch(gather, NP, [P, I, R], device=D); P = R; R = wp.zeros(NP, dtype=wp.vec3, device=D); wp.launch(gather, NP, [Q, I, R], device=D); Q = R
TOL = float(a.get('tol', 2e-3))
def solve(n):
    s = lambda x: x[:n]; X, R, Z, d, Ap, dg, nb, cf = map(s, (XX, RR, ZZ, PP_, AP, DG, NB, CF)); r0 = math.sqrt(wp.utils.array_inner(R, R) / n) + 1e-12
    wp.launch(Amul, n, [nb, cf, dg, X, Ap], device=D)
    wp.launch(resid, n, [R, Ap, Z, dg, d], device=D); rz = wp.utils.array_inner(R, Z); it = 0
    for it in range(1, 500):
        wp.launch(Amul, n, [nb, cf, dg, d, Ap], device=D); al = rz / max(wp.utils.array_inner(d, Ap), 1e-30); wp.launch(cgstep, n, [X, R, Z, d, Ap, dg, al], device=D); r2 = wp.utils.array_inner(R, Z)
        if it % 10 == 0 and math.sqrt(wp.utils.array_inner(R, R) / n) < max(TOL * r0, 2e-5): break
        wp.launch(cgdir, n, [Z, d, r2 / rz], device=D); rz = r2
    return it
@wp.kernel
def resid(R: wp.array(dtype=float), Ap: wp.array(dtype=float), Z: wp.array(dtype=float), DG: wp.array(dtype=float), d: wp.array(dtype=float)): t = wp.tid(); R[t] -= Ap[t]; Z[t] = R[t] / DG[t]; d[t] = Z[t]
# ---- run
t = 0.; n = 0; fr = 0; tw = time.time(); vmax = 1.; itt = 0; nf = math.ceil(T0 * FPS)
while t < T:
    dt = min(1 / 100, 1.6 * dx / max(vmax, .5)); tn = nf / FPS; hit = False
    if t + dt >= tn - 1e-6: dt = max(tn - t, 1e-5); hit = True
    if n % 6 == 0: sort()
    xp = 1.0 + (np.interp(t + dt, PT, PX)) / dx; up = wp.array(((np.interp(t + dt - LATE, PT, PX) - np.interp(t - LATE, PT, PX)) / dt * TALL).astype(np.float32), dtype=float, device=D); ip = int(xp)
    for x in (U, V, W, MU, MV, MW, CC): x.zero_()
    wp.launch(p2g, NP, [P, Q, U, V, W, MU, MV, MW, CC, nx, ny, nz], device=D)
    for f, m, e in ((U, MU, EU), (V, MV, EV), (W, MW, EW)): wp.launch(norm, f.shape, [f, m], device=D); wp.copy(e, f)
    wp.launch(surfcells, (nx, ny, nz), [CC, BED, NF, PHI, nx, ny, nz], device=D); wp.launch(phik, NP, [P, NF, PHI, nx, ny, nz], device=D)
    wp.launch(addg, W.shape, [W, G * dt], device=D); wp.launch(mark, (nx, ny, nz), [CC, WU, WV, WW, PHI, FL, ny, nz, ip], device=D); wp.utils.array_scan(FL, SC, False); nc = int(SC[NC - 1:].numpy()[0] + FL[NC - 1:].numpy()[0]); assert nc < MF, 'too many water cells'
    wp.launch(compact, NC, [FL, SC, LC, ny, nz], device=D); wp.launch(build, nc, [LC, FL, SC, PHI, U, V, W, WU, WV, WW, P3, up, ip, NB, CF, DG, RR, XX, nx, ny, nz], device=D); it = solve(nc); itt += it; P3.zero_(); wp.launch(putp, nc, [LC, XX, P3], device=D)
    wp.launch(project, U.shape, [FL, P3, PHI, U, V, W, MU, MV, MW, WU, WV, WW, up, ip, nx, ny, nz], device=D)
    for x in (EU, EV, EW): pass
    for f, e in ((U, EU), (V, EV), (W, EW)): wp.launch(diff, f.shape, [f, e], device=D)
    R3 = []
    for f, m, e, sx, sz in ((U, MU, EU, nx + 1, nz), (V, MV, EV, nx, nz), (W, MW, EW, nx, nz + 1)):
        for _ in range(2): wp.launch(extrap, f.shape, [f, m, e, T1, T2, T3, ny, sx, sz], device=D); wp.launch(extrap, f.shape, [T1, T2, T3, f, m, e, ny, sx, sz], device=D)
    if n % 10 == 0: VM.zero_()
    wp.launch(g2p, NP, [P, Q, U, V, W, EU, EV, EW, PHI, BED, dt, dx, FLIP, float(xp), nx, ny, nz, DP, DQ, DL, CN, MD, float(a.get('rate', 60)) * (dx / .02) ** 3, n, VM], device=D)
    wp.launch(white, MD, [DP, DQ, DL, U, V, W, PHI, BED, dt, dx, float(xp), nx, ny, nz], device=D)
    t += dt; n += 1
    if 'debug' in a and n % int(a['debug']) == 0: q = P.numpy(); qv = Q.numpy(); print('[d] t %.3f n %d cells %d cg %d r %.2e meanz %.3f topz %.3f vrms %.4f vz %.4f' % (t, n, nc, it, math.sqrt(wp.utils.array_inner(RR[:nc], RR[:nc]) / nc), q[:, 2].mean(), np.percentile(q[:, 2], 99.5), np.sqrt((qv ** 2).sum(1).mean()), qv[:, 2].mean()), 'P0 %.3f' % P3.numpy()[200, 100].max(), flush=True)
    if n % 10 == 1: vmax = min(float(VM.numpy()[0]), 8.)
    if n % 50 == 0: print('[w] t %.3f step %d dt %.4f vmax %.2f cg %.0f white %d  %.2f s/step' % (t, n, dt, vmax, itt / 50, int(CN.numpy()[0]), (time.time() - tw) / 50), flush=True); itt = 0; tw = time.time()
    if hit: s = surface(nf, t); nf += 1; print('[w] saved', nf - 1, 't %.3f' % t, s, flush=True)
print('[w] DONE', flush=True)
