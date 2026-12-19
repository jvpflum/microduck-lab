"""Path traces stills of scene.usda.  python render.py out=out\\t w=1280 h=720 spp=64 views=wide,curl"""
import sys, os, time, json, math
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'; T0 = time.time(); a = dict(x.split('=', 1) for x in sys.argv[1:]); W, HH, spp = int(a.get('w', 1280)), int(a.get('h', 720)), int(a.get('spp', 64)); R = os.environ['BEACH_ROOT']; out = a['out']; os.makedirs(out, exist_ok=True)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': W, 'height': HH, 'renderer': 'PathTracing', 'extra_args': ['--/rtx-transient/resourcemanager/enableTextureStreaming=false']})
def main():
    import carb, numpy as np, omni.usd, omni.replicator.core as rep
    from PIL import Image, ImageFilter
    from pxr import Usd, UsdGeom, UsdLux, Gf, Sdf
    s = carb.settings.get_settings(); f_ = lambda k, d: float(a.get(k, d)); cfg = {'/rtx/rendermode': 'PathTracing', '/rtx/pathtracing/spp': 4, '/rtx/pathtracing/totalSpp': spp, '/rtx/pathtracing/maxBounces': int(a.get('bounces', 12)), '/rtx/pathtracing/maxSpecularAndTransmissionBounces': int(a.get('spec', 24)), '/rtx/pathtracing/maxVolumeBounces': 8, '/rtx/pathtracing/optixDenoiser/enabled': True, '/rtx/pathtracing/optixDenoiser/blendFactor': f_('blend', .04), '/rtx/pathtracing/fireflyFilter/enabled': True, '/rtx/pathtracing/adaptiveSampling/enabled': False, '/rtx/materialDb/syncLoads': True, '/rtx/hydra/materialSyncLoads': True, '/rtx/post/histogram/enabled': False, '/rtx/post/dof/enabled': True, '/rtx/post/dof/overrideEnabled': False, '/rtx/post/bloom/enabled': True, '/rtx/post/bloom/scale': f_('bloom', .25), '/rtx/post/lensFlares/enabled': False, '/app/viewport/grid/enabled': False, '/rtx-transient/resourcemanager/enableTextureStreaming': False, '/rtx/post/tonemap/filmIso': f_('iso', 100), '/rtx/post/tonemap/op': int(a.get('op', 6))}
    def put():
        for k, v in cfg.items(): s.set(k, v)
    put(); c = omni.usd.get_context(); c.open_stage(os.path.join(R, a.get('scene', 'scene.usda')))
    for k in range(9000):
        app.update()
        if k > 40 and c.get_stage_loading_status()[2] == 0: break
    S = c.get_stage(); S.SetEditTarget(Usd.EditTarget(S.GetSessionLayer())); V3 = Gf.Vec3d; put(); print('[r] loaded %.0fs' % (time.time() - T0), flush=True)
    if 'cs' in a:
        for p in Usd.PrimRange(S.GetPseudoRoot()):
            for q in (p.GetAttributes() if p.GetTypeName() == 'Shader' else []):
                if q.GetTypeName() == Sdf.ValueTypeNames.Asset and q.GetName().startswith('inputs:'): q.SetColorSpace(a['cs'])
    if 'sun' in a: UsdLux.DistantLight(S.GetPrimAtPath('/World/Sun')).GetIntensityAttr().Set(f_('sun', 0))
    if 'sky' in a: UsdLux.DomeLight(S.GetPrimAtPath('/World/Sky')).GetIntensityAttr().Set(f_('sky', 0))
    if 'dome' in a: S.GetPrimAtPath('/World/Sky').GetAttribute('xformOp:rotateZ').Set(f_('dome', 0))
    for kv in filter(None, a.get('mat', '').split(';')):   # try a water setting without a rebuild: mat=absorb:2.2,.36,.17;milk:.02
        k, v = kv.split(':'); q = [float(t) for t in v.split(',')]; next(p for p in Usd.PrimRange(S.GetPseudoRoot()) if p.GetAttribute('inputs:' + k) and 'Sea' in str(p.GetPath())).GetAttribute('inputs:' + k).Set(Gf.Vec3f(*q) if len(q) == 3 else q[0])
    for h in a.get('hide', '').split(','):
        for p in (S.GetPrimAtPath('/World').GetChildren() if h else []):
            if p.GetName().startswith(h): UsdGeom.Imageable(p).MakeInvisible()
    cam = UsdGeom.Camera.Define(S, '/World/Film'); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(36. * HH / W); cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 3000)); op = cam.AddTransformOp(); VW = json.load(open(os.path.join(R, a.get('cams', 'views.json')))); rp = rep.create.render_product('/World/Film', (W, HH)); an = rep.AnnotatorRegistry.get_annotator('rgb'); an.attach([rp]); n = 0
    for nm in a.get('views', ','.join(VW)).split(','):
        v = VW[nm]; e, t = v['eye'], v['tgt']; fo = v.get('focus', t); cam.CreateFocalLengthAttr(float(v['f'])); cam.CreateFStopAttr(float(v['fstop']) * 100); cam.CreateFocusDistanceAttr(float(np.linalg.norm(np.array(e) - np.array(fo)))); op.Set(Gf.Matrix4d().SetLookAt(V3(*e), V3(*t), V3(math.sin(math.radians(v.get('roll', 0))), 0, math.cos(math.radians(v.get('roll', 0))))).GetInverse())
        ns = [p for p in S.GetPrimAtPath('/World').GetChildren() if p.GetName().startswith('Break')]
        for p in ns: UsdGeom.PrimvarsAPI(p).CreatePrimvar('doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(bool(v.get('open_shade', 0)))
        for _ in range(8): app.update()
        if n == 0: rep.orchestrator.step(rt_subframes=1)   # the capture tool notes its pass count here, so the sampling is set again afterwards
        put(); tm = time.time(); rep.orchestrator.step(rt_subframes=max(4, spp // 4)); im = np.array(an.get_data())[..., :3]; fp = os.path.join(out, nm + '.png'); Image.fromarray(im).save(fp + '.tmp', 'PNG', compress_level=3); os.replace(fp + '.tmp', fp); n += 1; print('[r]', nm, 'mean %.1f' % im.mean(), '%.1fs' % (time.time() - tm), flush=True)
    print('[r] FRAMES', n, flush=True)
try: main()
except BaseException:
    import traceback; traceback.print_exc()
print('[r] end %.0fs' % (time.time() - T0), flush=True); sys.stdout.flush(); os._exit(0)
