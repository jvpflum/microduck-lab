"""Path traces the film.  python filmrender.py out=out\\film4k w=3840 h=2160 spp=128 [f=0,50,100 | step=10] [roll=1]

Keeps the beach open and swaps only the two layers of each frame. Finished frames are skipped, so it can be stopped and started again.
wait=1 waits for water frames that film.py is still making. roll=1 also deletes each one after its picture is safe: all of them take about 90 GB.
It gives way: while a game or an editor is running it exits with code 3 between two frames (gofilm.py starts it again later)."""
import sys, os, time, json, math, subprocess
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'; T0 = time.time(); a = dict(x.split('=', 1) for x in sys.argv[1:]); W, HH, spp = int(a.get('w', 1280)), int(a.get('h', 720)), int(a.get('spp', 64)); R = os.environ['BEACH_ROOT']; out = a['out']; os.makedirs(out, exist_ok=True); FD = os.path.join(R, 'film') + os.sep; CODE = 1
BUSY = ('UltimaOffline', 'UnrealEditor', 'iRacing')
def busy(): t = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'], capture_output=True, text=True, errors='replace').stdout; return any('"' + b in t for b in BUSY)
want = [int(q) for q in a['f'].split(',')] if 'f' in a else list(range(int(a.get('from', 0)), int(a.get('to', 215)), int(a.get('step', 1)))); pic = lambda k: os.path.join(out, 'f_%04d.png' % k); todo = [k for k in want if not os.path.exists(pic(k))]
if not todo: print('[r] nothing to do', flush=True); sys.exit(0)
if busy(): print('[r] a game is running', flush=True); sys.exit(3)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'width': W, 'height': HH, 'renderer': 'PathTracing', 'extra_args': ['--/rtx-transient/resourcemanager/enableTextureStreaming=false']})
def main():
    global CODE
    import carb, numpy as np, omni.usd, omni.replicator.core as rep
    from PIL import Image
    from pxr import Usd, UsdGeom, Gf, Sdf
    s = carb.settings.get_settings(); f_ = lambda k, d: float(a.get(k, d)); cfg = {'/rtx/rendermode': 'PathTracing', '/rtx/pathtracing/spp': 4, '/rtx/pathtracing/totalSpp': spp, '/rtx/pathtracing/maxBounces': int(a.get('bounces', 12)), '/rtx/pathtracing/maxSpecularAndTransmissionBounces': int(a.get('spec', 24)), '/rtx/pathtracing/maxVolumeBounces': 8, '/rtx/pathtracing/optixDenoiser/enabled': True, '/rtx/pathtracing/optixDenoiser/blendFactor': f_('blend', .04), '/rtx/pathtracing/fireflyFilter/enabled': True, '/rtx/pathtracing/adaptiveSampling/enabled': False, '/rtx/materialDb/syncLoads': True, '/rtx/hydra/materialSyncLoads': True, '/rtx/post/histogram/enabled': False, '/rtx/post/dof/enabled': True, '/rtx/post/dof/overrideEnabled': False, '/rtx/post/bloom/enabled': True, '/rtx/post/bloom/scale': f_('bloom', .25), '/rtx/post/lensFlares/enabled': False, '/app/viewport/grid/enabled': False, '/rtx-transient/resourcemanager/enableTextureStreaming': False, '/rtx/post/tonemap/filmIso': f_('iso', 58), '/rtx/post/tonemap/op': int(a.get('op', 6))}
    def put():
        for k, v in cfg.items(): s.set(k, v)
    def wait(k):
        t = time.time(); n = 0
        while not (os.path.exists(FD + 'wat_%04d.usdc' % k) and os.path.exists(FD + 'mot_%04d.usdc' % k)):
            if 'wait' not in a or time.time() - t > 1800: raise RuntimeError('no water for frame %d' % k)
            time.sleep(1); n += 1
            if n % 20 == 0: app.update()
    fp = lambda n: (FD + n).replace('\\', '/'); wait(todo[0]); scene = os.path.join(R, 'film_%s.usda' % os.path.basename(out)); layers = lambda k: [fp('mot_%04d.usdc' % k), fp('wat_%04d.usdc' % k), fp('static.usdc'), os.path.join(R, 'set.usdc').replace('\\', '/')]
    open(scene, 'w').write('#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [%s]\n)\n' % ', '.join('@%s@' % q for q in layers(todo[0])))
    put(); c = omni.usd.get_context(); c.open_stage(scene)
    for k in range(9000):
        app.update()
        if k > 40 and c.get_stage_loading_status()[2] == 0: break
    S = c.get_stage(); S.SetEditTarget(Usd.EditTarget(S.GetSessionLayer())); V3 = Gf.Vec3d; put(); print('[r] loaded %.0fs' % (time.time() - T0), flush=True); cams = json.load(open(FD + 'cam.json')); LIFT = UsdGeom.Xformable(S.GetPrimAtPath('/World')).ComputeLocalToWorldTransform(0).ExtractTranslation(); print('[r] lift', LIFT, flush=True)
    cam = UsdGeom.Camera.Define(S, '/World/Film'); cam.CreateHorizontalApertureAttr(36.); cam.CreateVerticalApertureAttr(36. * HH / W); cam.CreateClippingRangeAttr(Gf.Vec2f(.02, 3000)); op = cam.AddTransformOp(); rp = rep.create.render_product('/World/Film', (W, HH)); an = rep.AnnotatorRegistry.get_annotator('rgb'); an.attach([rp]); n = 0; last = todo[0]; t00 = time.time()
    for k in todo:
        if n and busy(): print('[r] giving way to a game at frame %d' % k, flush=True); CODE = 3; return
        tm = time.time(); wait(k); t1 = time.time()
        if k != last:
            old = [Sdf.Layer.Find(q) for q in layers(last)[:2]]
            with Sdf.ChangeBlock(): S.GetRootLayer().subLayerPaths[:2] = layers(k)[:2]
            last = k; del old
        v = cams[k]; e, t, fo = v['eye'], v['tgt'], v['focus']; cam.CreateFocalLengthAttr(float(v['f'])); cam.CreateFStopAttr(float(v['fstop']) * 100); cam.CreateFocusDistanceAttr(float(np.linalg.norm(np.array(e) - np.array(fo)))); op.Set(Gf.Matrix4d().SetLookAt(V3(*e), V3(*t), V3(0, 0, 1)).GetInverse())
        for _ in range(8): app.update()
        if n == 0: rep.orchestrator.step(rt_subframes=1)   # the capture tool notes its pass count here, so the sampling is set again afterwards
        put(); t2 = time.time(); rep.orchestrator.step(rt_subframes=max(4, spp // 4)); im = np.array(an.get_data())[..., :3]
        if im.mean() < 8: raise RuntimeError('frame %d is black' % k)
        Image.fromarray(im).save(pic(k) + '.tmp', 'PNG', compress_level=2); os.replace(pic(k) + '.tmp', pic(k)); n += 1
        if 'roll' in a and k - 1 in want:   # the frame before this one is no longer open
            try: os.remove(FD + 'wat_%04d.usdc' % (k - 1))
            except OSError: pass
        print('[r] frame %d mean %.1f  wait %.1f load %.1f render %.1f  all %.1fs' % (k, im.mean(), t1 - tm, t2 - t1, time.time() - t2, time.time() - tm), flush=True)
    print('[r] FRAMES', n, '%.0fs' % (time.time() - t00), flush=True); CODE = 0
try: main()
except BaseException:
    import traceback; traceback.print_exc()
print('[r] end %.0fs' % (time.time() - T0), flush=True); sys.stdout.flush(); os._exit(CODE)
