"""Close-up check of what the ducks wear: one duck per item on a plain floor.  python fit.py, then render.py scene=fit.usda cams=fitviews.json"""
import json, kit as K, props as P, wear as W
from kit import *
S = stage(ROOT + os.sep + 'fit.usda'); P.materials(); pbr('Floor', (.42, .42, .42), .8); quad = P.quad; V = {}
xf('/World/Rest', trs((0, 0, -50))); duck('/World/Rest/d', trs((0, 0, 0)), {}, 'white'); W.learn('/World/Rest/d')
it = [('hat', 'purple', lambda f: W.sunhat(f('head_roll', 'sunhat'), 'ClothYellow')), ('cap', 'yellow', lambda f: W.cap(f('head_roll', 'cap'))), ('shades', 'navy', lambda f: (W.shades(f('head_roll', 'shades'), 'PlasticYellow', 'LensHot'), W.lei(f(None, 'lei')))), ('mask', 'coral', lambda f: (W.mask(f('head_roll', 'mask')), W.ring_(f(None, 'ring'), ('VinylYellow', 'VinylWhite')))), ('both', 'teal', lambda f: (W.shades(f('head_roll', 'shades')), W.sunhat(f('head_roll', 'sunhat')), W.lei(f(None, 'lei'))))]
for k, (n, c, go) in enumerate(it):
    pose = {**legs((-.010, -.060), (-.016, -.060)), **head(-.30, .34, .25, 0)}; p = '/World/D_' + n; f = duck(p, trs((0, k * 1., 5)), pose, c); z = 5 - soles(p); UsdGeom.Xformable(K.S.GetPrimAtPath(p)).GetOrderedXformOps()[0].Set(trs((0, k * 1., z + .5))); go(f)
    for s, e in (('a', (.42, .30, .30)), ('b', (.10, .52, .22)), ('c', (-.36, .30, .36))): V[n + s] = dict(eye=[e[0], k + e[1], .5 + e[2]], tgt=[.02, k, .66], f=52, fstop=22)
W.lounger('/World/Chair', '/World/Lounger', trs((0, 6, .5))); V['chaira'] = dict(eye=[.60, 6.28, .72], tgt=[0, 6, .62], f=45, fstop=22); V['chairb'] = dict(eye=[.02, 6.75, .62], tgt=[0, 6, .62], f=62, fstop=22); V['chairc'] = dict(eye=[.42, 6.36, .56], tgt=[.08, 6, .57], f=62, fstop=22)
quad('/World/Floor', [(-3, -3, .5), (3, -3, .5), (3, 8, .5), (-3, 8, .5)], 'Floor'); d = UsdLux.DomeLight.Define(S, '/World/Sky'); d.CreateIntensityAttr(700.); l = UsdLux.DistantLight.Define(S, '/World/Sun'); l.CreateAngleAttr(2.); l.CreateIntensityAttr(2200.); l.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(V3(3, 3, 4), V3(0, 0, 0), V3(0, 0, 1)).GetInverse()); S.GetRootLayer().Save(); json.dump(V, open(ROOT + os.sep + 'fitviews.json', 'w')); print('FIT OK')
