"""The textures that the fourth version added: the cooler's label, the snacks, the castle's flag and torn foam. Run after textures2.py."""
import numpy as np, math, os
from PIL import Image, ImageDraw, ImageFilter, ImageFont
r = np.random.default_rng(41); os.makedirs('tex', exist_ok=True)
def font(s, names=('arialbd.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf', 'DejaVuSans-Bold.ttf')):
    for f_ in names:
        try: return ImageFont.truetype(f_, s)
        except OSError: pass
    return ImageFont.load_default()
FUN = ('ariblk.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf')
def noise(h, w, c): f = np.hypot(*np.meshgrid(np.fft.fftfreq(w) * w, np.fft.fftfreq(h) * h)); q = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=(h, w))) * np.exp(-(f / c) ** 2))); return q / q.std()
def duck(d, x, y, s, body, beak, eye=(20, 24, 30)):   # a little swimming duck, facing right, s = half its length
    d.ellipse([x - s, y - s * .28, x + s * .62, y + s * .62], fill=body); d.polygon([(x - s * 1.12, y - s * .30), (x - s * .50, y + s * .02), (x - s * .80, y + s * .34)], fill=body); d.ellipse([x + s * .10, y - s * .92, x + s * .84, y - s * .18], fill=body); d.polygon([(x + s * .12, y - s * .5), (x + s * .72, y - s * .3), (x + s * .62, y + s * .3), (x - s * .1, y + s * .1)], fill=body); d.polygon([(x + s * .78, y - s * .66), (x + s * 1.22, y - s * .50), (x + s * .78, y - s * .38)], fill=beak); d.ellipse([x + s * .50, y - s * .72, x + s * .62, y - s * .60], fill=eye)
def fit(d, box, text, names, fill, stroke=0, sf=None):
    s = 10
    while True:
        b = d.textbbox((0, 0), text, font=font(s + 4, names), stroke_width=stroke)
        if b[2] - b[0] > box[2] - box[0] or b[3] - b[1] > box[3] - box[1]: break
        s += 4
    d.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), text, font=font(s, names), fill=fill, anchor='mm', stroke_width=stroke, stroke_fill=sf)
def worn(im, a=.05): q = np.asarray(im, np.float32) / 255; h, w = q.shape[:2]; return Image.fromarray((np.clip(q * (1 + a * .5 * noise(h, w, 9) + a * .3 * noise(h, w, 160))[..., None], 0, 1) * 255).astype(np.uint8))
# the label on the cooler
W, H = 2320, 772; im = Image.new('RGB', (W, H), (243, 236, 216)); d = ImageDraw.Draw(im); navy, red, yel = (18, 58, 92), (206, 58, 36), (246, 178, 40)
cx, cy = 430, 560
for k in range(26): a0 = 180 + k * 180 / 26; d.pieslice([cx - 1100, cy - 1100, cx + 1100, cy + 1100], a0, a0 + 180 / 52, fill=(250, 214, 140))
d.rectangle([0, 560, W, H], fill=(52, 150, 160))
for y, c in ((560, (243, 236, 216)), (640, (112, 190, 192))): pts = [(x, y + 16 * math.sin(x / 52.)) for x in range(0, W + 20, 8)]; d.line(pts, fill=c, width=14)
d.ellipse([cx - 250, 130, cx + 250, 630], fill=yel); d.rectangle([0, 575, 800, H], fill=(52, 150, 160)); d.line([(x, 572 + 14 * math.sin(x / 46.)) for x in range(0, 900, 8)], fill=(243, 236, 216), width=14); duck(d, cx - 10, 452, 215, (252, 250, 240), red); d.line([(x, 590 + 14 * math.sin(x / 46. + 2)) for x in range(150, 720, 8)], fill=(243, 236, 216), width=12)
fit(d, (800, 70, 2230, 330), 'QUACK', FUN, navy); fit(d, (800, 330, 2230, 590), 'SNACKS', FUN, red); fit(d, (850, 655, 2190, 728), 'KEEP COLD  \u2022  SHARE WITH YOUR FLOCK', FUN, (243, 236, 216)); d.rounded_rectangle([22, 22, W - 22, H - 22], 60, outline=navy, width=16); worn(im).save('tex/sign_cooler.png')
# a packet of crisps: front on the left half, back on the right
W, H = 2048, 1600; im = Image.new('RGB', (W, H), (238, 160, 30)); d = ImageDraw.Draw(im); cx = 512
for k in range(22): d.pieslice([cx - 1500, 760 - 1500, cx + 1500, 760 + 1500], k * 360 / 22, (k + .5) * 360 / 22, fill=(250, 190, 60))
d.rectangle([1024, 0, W, H], fill=(222, 140, 24)); d.rectangle([0, 0, W, 120], fill=(190, 40, 30)); d.rectangle([0, 1480, W, H], fill=(190, 40, 30)); d.ellipse([130, 560, 894, 1324], fill=(22, 92, 122)); duck(d, 490, 1010, 270, (252, 240, 200), (240, 120, 30)); im2 = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d2 = ImageDraw.Draw(im2); fit(d2, (90, 230, 934, 500), 'QUACKERS', FUN, (255, 250, 236), 22, (150, 24, 20)); im.paste(im2, (0, 0), im2); fit(d, (190, 1360, 834, 1440), 'SEA SALT CRUNCH', FUN, (110, 26, 18)); d.rounded_rectangle([1140, 560, 1930, 1300], 30, fill=(250, 240, 214))
for k in range(9): d.rectangle([1190, 620 + k * 70, 1190 + int(r.integers(420, 690)), 642 + k * 70], fill=(120, 110, 96))
im.transpose(Image.FLIP_TOP_BOTTOM).transpose(Image.FLIP_TOP_BOTTOM).save('tex/snack_bag.png')
# soda label, check paper
im = Image.new('RGB', (1024, 512), (246, 240, 222)); d = ImageDraw.Draw(im); d.rectangle([0, 0, 1024, 70], fill=red); d.rectangle([0, 442, 1024, 512], fill=red); d.ellipse([60, 100, 372, 412], fill=yel); duck(d, 205, 280, 105, (252, 250, 240), red); fit(d, (400, 110, 990, 270), 'POND', FUN, navy); fit(d, (400, 260, 990, 400), 'POP', FUN, red); im.save('tex/snack_soda.png')
n = 1024; y, x = np.mgrid[0:n, 0:n] // 128; q = np.where(((x + y) % 2)[..., None] == 0, np.array((.90, .88, .83)), np.array((.74, .10, .08))); Image.fromarray((np.clip(q * (1 + .02 * noise(n, n, 200))[..., None], 0, 1) * 255).astype(np.uint8)).save('tex/snack_check.png')
# the castle's flag: cloth with a white duck
im = Image.new('RGB', (1536, 1024), (170, 22, 18)); d = ImageDraw.Draw(im); d.ellipse([330, 180, 1010, 860], fill=(240, 232, 212)); duck(d, 650, 590, 235, (244, 180, 40), (214, 74, 24)); q = np.asarray(im, np.float32) / 255; y, x = np.mgrid[0:1024, 0:1536]; t = .90 + .07 * np.sin(x * math.pi / 3) * np.sin(y * math.pi / 3) + .03 * noise(1024, 1536, 60); Image.fromarray((np.clip(q * t[..., None], 0, 1) * 255).astype(np.uint8)).save('tex/flag_duck.png')
# torn foam: how long each spot of a bubbly sheet lasts as it thins. A flat histogram, one tile = 0.22 m. It decides where white water is see-through
from textures_worley import worley
N = 2048; ii, jj = np.mgrid[0:N, 0:N]; g = lambda c: noise(N, N, c); wx, wy = g(7), g(7); vx, vy = g(40), g(40); L = np.zeros((N, N))
for m, w, e0 in ((11, .30, .34), (27, .34, .34), (64, .30, .36), (150, .22, .40), (310, .14, .45)): f1, f2 = worley(N, m, m + 21); e = np.exp(-np.maximum(f2 - f1, 0) / (e0 * .5)); L += w * e[(ii + (wx * 22 + vx * 5).astype(int)) % N, (jj + (wy * 22 + vy * 5).astype(int)) % N]
L += .12 * g(5) + .05 * g(220); L = np.argsort(np.argsort(L.ravel())).reshape(N, N) / N ** 2; Image.fromarray((L * 255).astype(np.uint8)).save('tex/torn.png'); print('textures3 done')
