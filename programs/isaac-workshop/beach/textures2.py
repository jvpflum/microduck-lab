"""The textures that the second version of the beach added or changed: sand, swash holes, rock, foam bubbles and water ripples."""
from textures import *   # draws the rest first; set BEACH_NO_SKY to keep the sky that is already there
r = np.random.default_rng(14)
def spec(n, A): q = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * A)); return q / q.std()
# sand: one tile is 0.40 m. Pale, slightly grey beige, with light and dark mineral grains
N = 2048; g1 = grain(N, 300, 900); g2 = grain(N, 60, 240); g3 = grain(N, 4, 22); sp = r.random((N, N)); warm = np.clip(.5 + .25 * grain(N, 200, 900), 0, 1)[..., None]
c = (np.array((.72, .638, .527)) * warm + np.array((.67, .625, .55)) * (1 - warm)) * (1 + .12 * g1 + .06 * g2 + .035 * g3)[..., None]
for lo, hi, col in ((0, .016, (.16, .14, .13)), (.985, 1, (.95, .93, .88)), (.50, .512, (.55, .36, .25)), (.60, .610, (.40, .38, .37))): c = np.where(((sp > lo) & (sp < hi))[..., None], np.array(col), c)
png('sand_dif', c); nor('sand_nor', .9 * g1 + .8 * g2 + 1.2 * g3, .42)
# swash zone: bubble holes of 1 to 4 mm with a raised lip, tile 0.50 m. r = how dark, gb = slope
h = np.zeros((N, N)); d = np.zeros((N, N)); px = N / .50
for _ in range(900):
    R = (.0005 + .0015 * r.random() ** 3) * px; x, y = r.integers(0, N, 2); m = int(R * 3) + 2; i, j = np.mgrid[-m:m + 1, -m:m + 1]; q = np.hypot(i, j) / R; I, J = (x + i) % N, (y + j) % N; h[I, J] += -R * .8 * np.exp(-q ** 4) + R * .25 * np.exp(-((q - 1.5) / .4) ** 2); d[I, J] = np.maximum(d[I, J], np.exp(-q ** 4))
gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .5; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * .5; png('holes', np.dstack([d, np.clip(.5 - .35 * gx, 0, 1), np.clip(.5 + .35 * gy, 0, 1)]))
# water ripples, one tile = 0.80 m. Wind chop of 3 to 12 cm and capillaries of 0.6 to 2 cm, crests lie across u (the way the wave travels)
f = np.fft.fftfreq(N, .80 / N) * 2 * math.pi; KV, KU = np.meshgrid(f, f, indexing='ij'); K = np.hypot(KU, KV) + 1e-9; D = .22 + (KU / K) ** 2
hh = .0016 * spec(N, np.exp(-(np.log(K / 95.) / .42) ** 2 / 2) * D) + .00022 * spec(N, np.exp(-(np.log(K / 520.) / .40) ** 2 / 2) * D) + .00005 * spec(N, np.exp(-(np.log(K / 1300.) / .3) ** 2 / 2)); s = N / .80; nx = (np.roll(hh, -1, 1) - np.roll(hh, 1, 1)) * s / 2; ny = (np.roll(hh, -1, 0) - np.roll(hh, 1, 0)) * s / 2; print('ripple slope', nx.std(), ny.std())
png('ripple_nor', np.dstack([.5 - .5 * nx, .5 - .5 * ny, np.full_like(nx, 1.)]))   # slopes, not a unit normal
# foam bubbles, one tile = 0.12 m: cells of 1 to 5 mm
H_ = np.zeros((N, N)); o = np.full((N, N), 9.)
for m, w in ((26, 1.), (60, .55), (120, .3)):
    f1, f2 = worley(N, m, m + 1); H_ = np.maximum(H_, w * np.sqrt(np.clip(1 - (f1 / .62) ** 2, 0, 1)))
nor('bubble_nor', H_ * 9, 1.); png('bubble', .55 + .45 * H_)
# lace with holes at many sizes and thin ragged strands; a flat histogram, so foam amount = covered share. One tile = 1.1 m
L = np.zeros((N, N)); wx, wy = grain(N, 1.5, 7), grain(N, 1.5, 7); vx, vy = grain(N, 12, 40), grain(N, 12, 40); ii, jj = np.mgrid[0:N, 0:N]
for m, w, e0 in ((7, .42, .50), (17, .40, .46), (41, .26, .42), (97, .16, .40), (210, .09, .40)):
    f1, f2 = worley(N, m, m + 5); e = np.exp(-np.maximum(f2 - f1, 0) / (e0 * .45)); L += w * e[(ii + (wx * 34 + vx * 6).astype(int)) % N, (jj + (wy * 34 + vy * 6).astype(int)) % N]
L += .10 * grain(N, 2, 7) + .035 * grain(N, 60, 300); L = np.argsort(np.argsort(L.ravel())).reshape(N, N) / N ** 2; png('lace', L)
# rock: coarse sandstone with grain, pits and cracks, one tile = 1.6 m
w1, w2 = worley(N, 9, 77); k1, k2 = worley(N, 46, 78); crack = np.exp(-(w2 - w1)[(ii + (wx * 30).astype(int)) % N, (jj + (wy * 30).astype(int)) % N] / .028); pit = np.clip(1 - k1[(ii + (vx * 8).astype(int)) % N, jj] * 2.1, 0, 1) ** 1.5 * (grain(N, 2, 8) > .1); bed_ = grain(N, 2, 9) * .4
g4, g5 = grain(N, 8, 60), grain(N, 60, 500); hr = .9 * g4 + .55 * g5 - 2.6 * crack - 1.6 * pit + bed_; nor('rock_nor', hr, .55); v = .86 + .10 * g4 + .07 * g5 - .42 * crack - .25 * pit; png('rock_dif', np.array((.66, .60, .53)) * np.clip(v, .15, 1.3)[..., None])
# quiet water: ripples of 8 to 45 mm that run every way, one tile = 0.36 m. Slopes times 12, so that 8 bits are fine enough
f = np.fft.fftfreq(N, .36 / N) * 2 * math.pi; KV, KU = np.meshgrid(f, f, indexing='ij'); K = np.hypot(KU, KV) + 1e-9; q_ = np.fft.fft2(r.normal(size=(N, N))) * (np.exp(-(np.log(K / 230.) / .45) ** 2 / 2) / K + .35 * np.exp(-(np.log(K / 620.) / .35) ** 2 / 2) / K); sx = np.real(np.fft.ifft2(1j * KU * q_)); sy = np.real(np.fft.ifft2(1j * KV * q_)); k = .012 / math.sqrt((sx.var() + sy.var()) / 2); png('still_nor', np.dstack([.5 - 6 * k * sx, .5 - 6 * k * sy, np.ones_like(sx)]))
# chunky kelp and dry weed
print('textures2 done')
