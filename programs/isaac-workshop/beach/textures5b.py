"""v5 labels: three bottle labels and an ice-pop wrapper, all original designs. Reuses the drawing helpers of textures3.py."""
import numpy as np
from PIL import Image, ImageDraw
src = open('textures3.py').read(); src = src[:src.index('# the label on the cooler')]; exec(src)
red, yel, navy = (205, 45, 40), (250, 190, 40), (25, 40, 90)
def label(name, bg, band, word1, word2, c1, c2, disc, fruit=None):
    im = Image.new('RGB', (1024, 512), bg); d = ImageDraw.Draw(im); d.rectangle([0, 0, 1024, 58], fill=band); d.rectangle([0, 454, 1024, 512], fill=band)
    for k in range(0, 1024, 64): d.rectangle([k, 62, k + 30, 70], fill=band)
    d.ellipse([70, 110, 360, 400], fill=disc); duck(d, 215, 285, 100, (252, 250, 240), c2); fit(d, (400, 110, 990, 265), word1, FUN, c1); fit(d, (400, 265, 990, 405), word2, FUN, c2)
    d.text((420, 415), 'NATURAL FLAVOURS  *  12 FL OZ', fill=c1)
    im = worn(im, .04) if 'worn' in globals() else im; im.save('tex/%s.png' % name)
label('label_quackola', (240, 232, 214), red, 'QUACK', 'COLA', navy, red, yel)
label('label_duckade', (230, 244, 214), (40, 140, 50), 'DUCK', 'ADE', (20, 80, 30), (60, 150, 40), (250, 230, 80))
label('label_sunny', (252, 238, 205), (240, 120, 20), 'SUNNY', 'POP', (150, 60, 10), (235, 110, 20), (255, 210, 80))
# ice-pop wrapper: stripes, a frosty band and the name; crimped ends are geometry
im = Image.new('RGB', (1024, 512), (60, 150, 220)); d = ImageDraw.Draw(im)
for k in range(-512, 1024, 70): d.polygon([(k, 0), (k + 35, 0), (k + 35 + 200, 512), (k + 200, 512)], fill=(90, 175, 235))
d.rectangle([0, 170, 1024, 340], fill=(250, 250, 245)); fit(d, (330, 185, 990, 325), 'ICY QUACK', FUN, (220, 40, 60)); duck(d, 180, 260, 80, (250, 220, 60), (240, 120, 20))
d.rectangle([0, 0, 1024, 26], fill=(230, 235, 240)); d.rectangle([0, 486, 1024, 512], fill=(230, 235, 240)); im.save('tex/pop_wrap.png')
print('TEX5B OK', flush=True)
