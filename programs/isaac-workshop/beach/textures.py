"""Draws every texture the beach uses. Writes tex/*.png and tex/sky.hdr. Python with NumPy and Pillow."""
import numpy as np, os, math
from PIL import Image, ImageDraw, ImageFont
r = np.random.default_rng(4); os.makedirs('tex', exist_ok=True)
SUN_AZ, SUN_EL = math.radians(float(os.environ.get('SUN_AZ', 148))), math.radians(float(os.environ.get('SUN_EL', 12)))   # azimuth from +x (land) towards +y
def png(n, x): Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)).save('tex/%s.png' % n)
def nor(n, h, k=1.):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k; gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    v = np.dstack([-gx, gy, np.ones_like(h)]); v /= np.linalg.norm(v, axis=2)[..., None]; png(n, v * .5 + .5)
def grain(n, lo, hi):
    f = np.fft.fftfreq(n) * n; k = np.hypot(*np.meshgrid(f, f)); q = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-(k / hi) ** 2) * (1 - np.exp(-(k / lo) ** 2)))); return q / q.std()
def worley(n, m, seed=0):   # tileable cell distances F1, F2
    q = np.random.default_rng(seed).random((m, m, 2)); g = (np.arange(n) + .5) / n * m; X, Y = np.meshgrid(g, g); ci, cj = X.astype(int), Y.astype(int); F1 = np.full((n, n), 9.); F2 = F1.copy()
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            p = q[(cj + dj) % m, (ci + di) % m]; d = np.hypot(ci + di + p[..., 0] - X, cj + dj + p[..., 1] - Y); F2 = np.where(d < F1, F1, np.minimum(F2, d)); F1 = np.minimum(F1, d)
    return F1, F2
# sand, foam and ripples: see textures2.py, which draws over these
# sand: one tile is 0.40 m, so a pixel is 0.2 mm, about half a grain
N = 2048; g1 = grain(N, 300, 900); g2 = grain(N, 60, 240); g3 = grain(N, 4, 22); sp = r.random((N, N)); b = np.array((.66, .52, .36))
c = b * (1 + .13 * g1 + .07 * g2 + .05 * g3)[..., None]; c = np.where((sp < .012)[..., None], np.array((.20, .15, .11)), c); c = np.where((sp > .985)[..., None], np.array((.93, .88, .78)), c); c = np.where(((sp > .5) & (sp < .51))[..., None], np.array((.62, .34, .20)), c)
png('sand_dif', c); nor('sand_nor', .9 * g1 + .8 * g2 + 1.2 * g3, .42)
# foam: lace between bubbles at three sizes; bright = the last place foam disappears from
N = 2048; L = np.zeros((N, N)); wx, wy = grain(N, 2, 9), grain(N, 2, 9); ii, jj = np.mgrid[0:N, 0:N]
for m, w in ((13, .50), (31, .32), (83, .18)):
    f1, f2 = worley(N, m, m); e = 1 - np.clip((f2 - f1) / .42, 0, 1); L += w * e[(ii + (wx * 13).astype(int)) % N, (jj + (wy * 13).astype(int)) % N]
L += .06 * grain(N, 3, 10); L = np.argsort(np.argsort(L.ravel())).reshape(N, N) / N ** 2   # flat histogram: foam amount = covered share
png('lace', L)
# small wind ripples on the water, one tile = 0.6 m
f = np.fft.fftfreq(1024) * 1024; KX, KY = np.meshgrid(f, f); K = np.hypot(KX, KY) + 1e-9; A = np.exp(-(8 / K) ** 2) * K ** -2.3 * (.25 + (KX / K) ** 2) * np.exp(-(K / 130) ** 2); h = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(1024, 1024))) * A)); nor('ripple_nor', h / h.std(), 2.2)
# cloth
n = 512; y, x = np.mgrid[0:n, 0:n] / n; u, v = x * 32, y * 32; over = ((np.floor(u) + np.floor(v)) % 2) == 0; wv = np.where(over, np.sin(np.pi * (u % 1)) * .6 + .4 * np.abs(np.sin(np.pi * (v % 1))), np.sin(np.pi * (v % 1)) * .6 + .4 * np.abs(np.sin(np.pi * (u % 1)))); nor('weave_nor', wv + .08 * grain(n, 40, 200), 3.); png('weave_dif', np.dstack([.80 + .20 * wv + .02 * grain(n, 20, 90)] * 3))
n = 1024; t = np.clip(1 - worley(n, 70, 5)[0] * 1.15, 0, 1) ** .7; t = t + .16 * grain(n, 60, 260); nor('terry_nor', t, 4.5); png('terry_dif', np.dstack([.62 + .38 * np.clip(t, 0, 1)] * 3))
# straw, coiled rope and wood
n = 1024; y, x = np.mgrid[0:n, 0:n] / n; a = np.abs(np.sin(np.pi * (x * 24 + .5 * (np.floor(y * 24) % 2)))) * np.abs(np.sin(np.pi * y * 24)) ** .6; nor('straw_nor', a + .10 * grain(n, 60, 260), 4.); png('straw_dif', np.array((.80, .62, .34)) * (.62 + .40 * a + .05 * grain(n, 8, 60))[..., None])
w = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.exp(-((KY / 190) ** 2)) * np.exp(-((KX / 5.) ** 2)))); w /= w.std(); rg = np.sin(2 * np.pi * (y * 9 + .22 * w)) * .5 + .5; W = .55 + .22 * rg + .16 * w * .5 + .03 * grain(n, 80, 300)
png('wood_dif', np.array((.72, .50, .32)) * (W * 1.25)[..., None]); nor('wood_nor', W + .12 * w, 2.4); png('drift_dif', np.array((.56, .51, .45)) * (W * 1.25)[..., None]); png('paintwood_dif', np.dstack([.86 + .10 * W + .03 * w] * 3))
png('bark_dif', np.array((.44, .34, .25)) * (.75 + .30 * W + .10 * grain(n, 30, 160))[..., None]); nor('bark_nor', 1.5 * w + .7 * grain(n, 40, 200), 1.4)
nor('lump_nor', .6 * grain(n, 8, 30) + .35 * grain(n, 40, 150), .6)
# leaf: green along the rib, yellow at the tips (u across, v along)
png('leaf_dif', (np.array((.13, .30, .045)) * (1 - y[..., None]) + np.array((.34, .40, .08)) * y[..., None]) * (1 + .10 * np.sin(2 * np.pi * x * 24) + .05 * grain(n, 20, 100))[..., None])
# surfboards: nose at the top
def board(n, base, stripes, fin):
    im = Image.new('RGB', (1024, 3072), base); d = ImageDraw.Draw(im)
    for x0, x1, col in stripes: d.rectangle([x0 * 1024, 0, x1 * 1024, 3072], fill=col)
    fin(d); q = np.asarray(im, float) / 255; png(n, q * (1 + .012 * np.resize(grain(1024, 80, 300), (3072, 1024)))[..., None])
def sunrise(d):
    cx, cy = 512, 1080
    for k in range(18):
        a0 = k * 20 - 5; d.pieslice([cx - 1500, cy - 1500, cx + 1500, cy + 1500], a0, a0 + 10, fill=(250, 178, 62))
    d.ellipse([cx - 250, cy - 250, cx + 250, cy + 250], fill=(236, 78, 48)); d.rectangle([0, 1450, 1024, 1530], fill=(245, 240, 226)); d.rectangle([0, 1560, 1024, 3072], fill=(16, 118, 138)); d.rectangle([0, 1640, 1024, 1670], fill=(245, 240, 226)); d.rectangle([500, 0, 524, 3072], fill=(70, 42, 24))
def plain(d): d.rectangle([500, 0, 524, 3072], fill=(90, 56, 32))
def bands(d):
    for k, col in enumerate(((232, 66, 52), (246, 146, 48), (250, 208, 88), (40, 160, 160))): d.polygon([(0, 1900 + k * 130), (1024, 1500 + k * 130), (1024, 1620 + k * 130), (0, 2020 + k * 130)], fill=col)
    plain(d)
board('board_a', (250, 208, 110), [], sunrise); board('board_b', (244, 240, 228), [(.10, .16, (228, 70, 56)), (.84, .90, (228, 70, 56))], plain); board('board_c', (238, 236, 226), [], bands); board('board_d', (40, 164, 160), [(.30, .34, (245, 240, 226)), (.66, .70, (245, 240, 226))], plain)
# signs
def font(s):
    for f_ in ('arialbd.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf', 'DejaVuSans-Bold.ttf'):
        try: return ImageFont.truetype(f_, s)
        except OSError: pass
    return ImageFont.load_default()
def sign(n, size, bg, fg, lines, s):
    im = Image.new('RGB', size, bg); d = ImageDraw.Draw(im); d.rounded_rectangle([14, 14, size[0] - 14, size[1] - 14], 26, outline=fg, width=8); f_ = font(s); H = len(lines) * s * 1.18
    for k, l in enumerate(lines): d.text((size[0] / 2, size[1] / 2 - H / 2 + (k + .5) * s * 1.18), l, font=f_, fill=fg, anchor='mm')
    im.save('tex/%s.png' % n)
sign('sign_guard', (1600, 360), (196, 30, 28), (250, 246, 236), ['LIFEGUARD'], 220); sign('sign_rules', (900, 1000), (248, 244, 232), (24, 60, 92), ['NO RUNNING', 'WADDLING', 'ONLY'], 124); sign('sign_cooler', (900, 300), (248, 244, 232), (18, 92, 128), ['QUACK SNACKS'], 100)
# ---- sky with low clouds lit by a setting sun; the sun itself is a separate light
def sky(path, w=6144, h=3072):
    el = (.5 - (np.arange(h) + .5) / h) * math.pi; az = (np.arange(w) + .5) / w * 2 * math.pi; E, Z = np.meshgrid(el, az, indexing='ij'); t = np.clip(E / (math.pi / 2), 0, 1)
    cg = np.clip(np.sin(E) * math.sin(SUN_EL) + np.cos(E) * math.cos(SUN_EL) * np.cos(Z - SUN_AZ), -1, 1); g = np.arccos(cg); side = .5 + .5 * np.cos(Z - SUN_AZ)
    mix = lambda a, b, k: np.array(a) * (1 - k[..., None]) + np.array(b) * k[..., None]
    hor = mix((.46, .48, .64), (1.05, .60, .36), side ** 1.6); mid = mix((.20, .37, .74), (.34, .44, .70), side ** 2); top = np.array((.065, .17, .50))
    k = np.clip(t / .20, 0, 1) ** .75; c = hor * (1 - k[..., None]) + mid * k[..., None]; k = np.clip((t - .14) / .80, 0, 1) ** .62; c = c * (1 - k[..., None]) + top * k[..., None]
    c += np.array((2.2, 1.05, .36)) * np.exp(-g / .085)[..., None] * 1.5 + np.array((1.2, .52, .18)) * np.exp(-g / .30)[..., None] * .55
    c += np.array((9., 4.6, 1.7)) * np.exp(-g / .026)[..., None]
    # clouds: noise on a flat layer, so they shrink towards the horizon
    n = 2048; f = np.fft.fftfreq(n) * n; KX, KY = np.meshgrid(f, f); K = np.hypot(KX, KY * .55); K[0, 0] = 1
    q = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * K ** -1.75 * (K > 2.5))); q /= q.std(); st = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * np.hypot(KX, KY * .16).clip(1) ** -1.7 * (K > 2))); st /= st.std()
    d = 1 / np.maximum(np.sin(np.maximum(E, 0)) + .045, .045); U, V = d * np.cos(Z), d * np.sin(Z)
    def look(im, u, v): x, y = u % n, v % n; i, j = x.astype(int), y.astype(int); a, b = x - i, y - j; i1, j1 = (i + 1) % n, (j + 1) % n; return (im[i, j] * (1 - a) + im[i1, j] * a) * (1 - b) + (im[i, j1] * (1 - a) + im[i1, j1] * a) * b
    for im, s, lo, hi, dens in ((q, 68., .55, 1.9, .92), (st, 34., .5, 2.2, .55)):
        m = look(im, U * s, V * s); toward = look(im, U * s + 7 * math.cos(SUN_AZ), V * s + 7 * math.sin(SUN_AZ)); al = np.clip((m - lo) / (hi - lo), 0, 1); al = al * al * (3 - 2 * al) * dens * np.clip(E / .05, 0, 1) * np.clip(1.15 - .55 * t, 0, 1)
        lit = np.clip(.55 + (m - toward) * 1.3, 0, 1); near = np.exp(-g / .55); col = mix((.42, .42, .55), (1.25, .74, .46), lit) * (1 + 1.3 * near)[..., None]; c = c * (1 - al[..., None]) + col * al[..., None]
    hz = np.exp(-np.maximum(E, 0) / .030)[..., None]; c = c * (1 - .55 * hz) + hor * .55 * hz; c[E < 0] = (hor * .30 + np.array((.10, .12, .13)))[E < 0]
    c += np.array((95., 56., 22.)) * np.clip((.0085 - g) / .0045, 0, 1)[..., None]; c = c[:, ::-1]   # the sun's disc, for the camera and for glitter; the dome light reads longitude backwards
    m = c.max(-1); e = np.ceil(np.log2(np.maximum(m, 1e-9))); o = np.zeros((h, w, 4), np.uint8); o[..., :3] = np.clip(c / (2. ** e)[..., None] * 256, 0, 255); o[..., 3] = e + 128
    open(path, 'wb').write(b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n' % (h, w) + o.tobytes()); Image.fromarray((np.clip(1 - np.exp(-c[::4, ::4] * 1.1), 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)).save('tex/sky_preview.png')
if not os.environ.get('BEACH_NO_SKY'): sky('tex/sky.hdr')
print('textures done')
