"""Quick look at simulated waves without rendering: slices along the shore and a shaded view from above.  python look.py sim\\test 40,44,48 out.png"""
import sys, numpy as np, shore
from PIL import Image, ImageDraw
d, fr, o = sys.argv[1], [int(q) for q in sys.argv[2].split(',')], sys.argv[3]; S = 90; X0, X1, WH = -11.4, 4.0, shore.WY / 2; W = int((X1 - X0) * S); rows = []
for f in fr:
    q = np.load(d + '/f_%04d.npz' % f); v, F, wp, ph = q['v'], q['f'], q['wp'], q['wphi']; im = Image.new('RGB', (W, 1240), (250, 250, 250)); g = ImageDraw.Draw(im)
    for k, y0 in enumerate((0., 2., -5.)):   # slices
        s = v[:, 1] - y0; t = s[F]; c = F[(t.min(1) < 0) & (t.max(1) >= 0)]; oy = 70 + k * 95; px = lambda p: ((p[0] - X0) * S, oy - p[1] * S)
        w = wp[np.abs(wp[:, 1] - y0) < .03]; w = w[::max(1, len(w) // 20000)]
        for p in w: g.point(px((p[0], p[2])), fill=(150, 190, 235))
        for a in c:
            e = []
            for i in range(3):
                p, r = v[a[i]], v[a[(i + 1) % 3]]
                if (p[1] < y0) != (r[1] < y0): u = (y0 - p[1]) / (r[1] - p[1]); e.append(px((p + (r - p) * u)[[0, 2]]))
            if len(e) == 2: g.line(e, fill=(0, 60, 130))
        xs = np.linspace(X0, X1, 400); g.line([px(p) for p in zip(xs, shore.bed(xs, y0))], fill=(190, 140, 60)); g.text((4, oy - 60), 't %.2f  y %.1f' % (q['t'], y0), fill=0)
    n = int(shore.WY * 30); wid = int((X1 - X0) * 30); H = np.full((wid, n), -9.); ix = ((v[:, 0] - X0) * 30).astype(int).clip(0, wid - 1); iy = ((v[:, 1] + WH) * 30).astype(int).clip(0, n - 1); np.maximum.at(H, (ix, iy), v[:, 2]); H[H < -8] = 0
    sh = np.clip(.5 + np.gradient(H, axis=0) * 5, 0, 1); C = np.zeros(H.shape); j = np.abs(ph) < .8; np.add.at(C, (((wp[j, 0] - X0) * 30).astype(int).clip(0, wid - 1), ((wp[j, 1] + WH) * 30).astype(int).clip(0, n - 1)), 1); C = np.clip(C / max(np.percentile(C[C > 0], 90) if (C > 0).any() else 1, 1), 0, 1)
    R = np.dstack([sh * .3, sh * .7, sh * .9]); R = R * (1 - C[..., None]) + C[..., None]; im.paste(Image.fromarray((R * 255).astype(np.uint8)).resize((W, int(W * wid / n))), (0, 305)); rows.append(im)   # from above, sea at the top, y to the right
I = Image.new('RGB', (W, 1240 * len(rows)))
for k, m in enumerate(rows): I.paste(m, (0, 1240 * k))
I.save(o); print('ok')
