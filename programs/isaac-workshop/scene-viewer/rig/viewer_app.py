"""Microduck scene viewer: streams a live RTX view of a scene to a browser and lets the browser fly the camera.

    python viewer_app.py --config scenes.json [--scene xmas] [--public-ip 100.x.y.z]

Video goes over Kit's WebRTC livestream (NVENC, signalling 49100/tcp, media 47998/udp). Camera, scene and render
controls go over a small WebSocket on --ctl-port (default 8212), which also serves saved stills at /shots/<file>.
See ../README.md.
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(HERE, "scenes.json"))
ap.add_argument("--scene", default=None)
ap.add_argument("--public-ip", default=os.environ.get("MDVIEW_PUBLIC_IP", ""))
ap.add_argument("--ctl-port", type=int, default=int(os.environ.get("MDVIEW_CTL_PORT", "8212")))
ap.add_argument("--width", type=int, default=2560)
ap.add_argument("--height", type=int, default=1440)
ap.add_argument("--idle-quit", type=float, default=float(os.environ.get("MDVIEW_IDLE_QUIT", "1800")),
                help="exit after this many seconds with no viewer connected, to give the GPU back (0 = never)")
args, _ = ap.parse_known_args()

CFG = json.load(open(args.config))
SCENES = CFG["scenes"]
SHOTS_DIR = os.path.expandvars(CFG.get("shots_dir", os.path.join(HERE, "shots")))
os.makedirs(SHOTS_DIR, exist_ok=True)
BOOKMARKS_FILE = os.path.join(SHOTS_DIR, "bookmarks.json")

# RTX Real-Time 2.0 is the live navigation renderer; the path tracer is the hero renderer.
LIVE, HERO = CFG.get("live_rendermode", "RealTimePathTracing"), "PathTracing"

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({
    "width": args.width, "height": args.height, "window_width": args.width, "window_height": args.height,
    "headless": True, "hide_ui": True, "renderer": LIVE, "display_options": 0,
})

import carb  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

from camera import CameraRig  # noqa: E402
from ctlserver import ControlServer  # noqa: E402

S = carb.settings.get_settings()


def enable(ext):
    mgr = omni.kit.app.get_app().get_extension_manager()
    ok = mgr.set_extension_enabled_immediate(ext, True)
    print(f"[viewer] extension {ext}: {'on' if ok else 'FAILED'}", flush=True)
    return ok


# ---- livestream
LS = "/exts/omni.kit.livestream.app/primaryStream"
S.set(f"{LS}/signalPort", 49100)
S.set(f"{LS}/streamPort", 47998)
S.set(f"{LS}/allowDynamicResize", True)
if args.public_ip:
    S.set(f"{LS}/publicIp", args.public_ip)
S.set("/app/window/drawMouse", False)
S.set("/app/livestream/allowResize", True)
if not enable("omni.kit.livestream.app"):
    enable("omni.kit.livestream.webrtc")

# ---- quiet viewport: no grid, gizmos, HUD or menu bar in the picture
for k, v in {
    "/app/viewport/grid/enabled": False, "/app/viewport/outline/enabled": False,
    "/persistent/app/viewport/displayOptions": 0, "/app/viewport/show/camera": False,
    "/app/viewport/show/lights": False, "/app/viewport/show/audio": False,
    "/exts/omni.kit.viewport.menubar.core/visible": False, "/app/viewport/defaults/hud/visible": False,
    "/app/window/hideUi": True, "/app/asyncRendering": False,
}.items():
    S.set(k, v)

from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402

try:  # hide the viewport's own menu bar widgets if the extension is present
    import omni.kit.viewport.menubar.core as _mb  # noqa: F401

    S.set("/exts/omni.kit.viewport.menubar.core/visible", False)
except Exception:
    pass

ctl = ControlServer(args.ctl_port, SHOTS_DIR)
ctl.start()
ctl.ready.wait(5)

CAM = "/Viewer/Cam"
rig = CameraRig()
ctx = omni.usd.get_context()

R = dict(  # render state the client can change
    mode=CFG.get("default_mode", "auto"),  # live | auto | pt
    dlss=int(CFG.get("dlss", 2)),  # 0 performance, 1 balanced, 2 quality, 3 auto
    fg=False, dof=False, ev=0.0, hero_spp=int(CFG.get("hero_spp", 512)), bloom=True,
)
st = dict(scene=None, loading=None, loading_since=0.0, cam_op=None, cam=None, still=0.0, rendermode=None,
          last_client=time.time(), bookmarks=[], user_bm={}, timeline=None)


def load_user_bookmarks():
    try:
        return json.load(open(BOOKMARKS_FILE))
    except Exception:
        return {}


st["user_bm"] = load_user_bookmarks()


def scene_bookmarks(sid):
    sc = SCENES[sid]
    out = []
    vf = sc.get("views")
    if vf and os.path.isfile(os.path.expandvars(vf)):
        for v in json.load(open(os.path.expandvars(vf))):
            out.append(dict(name=v["name"], eye=v["eye"], tgt=v["tgt"], f=v.get("f", 35), fstop=v.get("fstop", 0),
                            focus=v.get("focus")))
    for v in sc.get("bookmarks", []):
        out.append(v)
    for v in st["user_bm"].get(sid, []):
        out.append(dict(v, user=True))
    return out


def set_rendermode(m):
    if st["rendermode"] == m:
        return
    S.set("/rtx/rendermode", m)
    st["rendermode"] = m


def apply_render():
    S.set("/rtx/post/dlss/execMode", R["dlss"])
    S.set("/rtx-transient/dlssg/enabled", bool(R["fg"]))
    S.set("/rtx/post/dof/enabled", bool(R["dof"]))
    S.set("/rtx/post/dof/overrideEnabled", False)
    S.set("/rtx/post/bloom/enabled", bool(R["bloom"]))
    S.set("/rtx/post/histogram/enabled", False)
    S.set("/rtx/post/lensFlares/enabled", False)
    S.set("/rtx/materialDb/syncLoads", False)  # keep frames flowing while textures stream in
    # path tracer: progressive, denoised, enough bounces for glass, water and snow
    S.set("/rtx/pathtracing/spp", 1)
    S.set("/rtx/pathtracing/totalSpp", R["hero_spp"])
    S.set("/rtx/pathtracing/maxBounces", 8)
    S.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 12)
    S.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    S.set("/rtx/pathtracing/fireflyFilter/enabled", True)
    S.set("/rtx/pathtracing/adaptiveSampling/enabled", False)
    for k, v in SCENES.get(st["scene"] or "", {}).get("settings", {}).items():
        S.set(k, v)
    if st["cam"] is not None:
        st["cam"].GetExposureAttr().Set(float(R["ev"]))
    if R["mode"] == "live":
        set_rendermode(LIVE)
    elif R["mode"] == "pt":
        set_rendermode(HERO)


def make_camera(stage):
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    UsdGeom.Scope.Define(stage, "/Viewer")
    cam = UsdGeom.Camera.Define(stage, CAM)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 2000))
    cam.CreateExposureAttr(float(R["ev"]))
    st["cam_op"] = cam.AddTransformOp(opSuffix="viewer")
    st["cam"] = cam
    vp = get_active_viewport()
    if vp is not None:
        vp.camera_path = CAM
    return cam


def push_camera():
    cam = st["cam"]
    if cam is None:
        return
    eye, tgt = rig.eye_target()
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(0, 0, 1)).GetInverse()
    st["cam_op"].Set(m)
    cam.GetFocalLengthAttr().Set(float(rig.focal))
    if R["dof"] and rig.fstop > 0:
        cam.GetFStopAttr().Set(float(rig.fstop))
        cam.GetFocusDistanceAttr().Set(float(max(0.02, rig.focus)))
    else:
        cam.GetFStopAttr().Set(0.0)


def scene_list():
    return [dict(id=k, name=v.get("name", k), blurb=v.get("blurb", "")) for k, v in SCENES.items()]


def hello(cid=None):
    ctl.broadcast(dict(t="hello", scenes=scene_list(), scene=st["scene"], bookmarks=st["bookmarks"], render=R,
                       cam=rig.state(), timeline=st["timeline"]), cid)


def open_scene(sid):
    if sid not in SCENES or st["loading"]:
        return
    path = os.path.expandvars(SCENES[sid]["usd"])
    print(f"[viewer] opening {sid}: {path}", flush=True)
    st.update(loading=sid, loading_since=time.time(), cam=None, cam_op=None)
    ctl.broadcast(dict(t="loading", scene=sid, p=0.0, msg="Opening " + SCENES[sid].get("name", sid)))
    import asyncio

    asyncio.ensure_future(ctx.open_stage_async(path))


def finish_open():
    sid = st["loading"]
    sc = SCENES[sid]
    stage = ctx.get_stage()
    st.update(scene=sid, loading=None, rendermode=None)
    make_camera(stage)
    st["bookmarks"] = scene_bookmarks(sid)
    home = sc.get("home") or (st["bookmarks"][0] if st["bookmarks"] else dict(eye=[3, -3, 1.5], tgt=[0, 0, .5], f=35))
    rig.__init__(home["eye"], home["tgt"], home.get("f", 35), sc.get("speed", 1.0))
    rig.fstop = float(home.get("fstop", 0) or 0)
    tl = None
    if stage.HasAuthoredTimeCodeRange() and stage.GetEndTimeCode() > stage.GetStartTimeCode():
        tl = dict(start=stage.GetStartTimeCode(), end=stage.GetEndTimeCode(), fps=stage.GetTimeCodesPerSecond())
    st["timeline"] = tl
    apply_render()
    push_camera()
    print(f"[viewer] scene {sid} ready in {time.time() - st['loading_since']:.0f}s", flush=True)
    hello()


def save_still():
    vp = get_active_viewport()
    name = time.strftime("view-%Y%m%d-%H%M%S") + ".png"
    capture_viewport_to_file(vp, os.path.join(SHOTS_DIR, name))
    return name


def handle(cid, m):
    t = m.get("t")
    st["last_client"] = time.time()
    if t == "_open":
        hello(cid)
    elif t == "in":
        rig.set_intent(m.get("mv", (0, 0, 0)), m.get("boost"))
        lk = m.get("look")
        if lk:
            rig.look(float(lk[0]), float(lk[1]))
        if m.get("zoom"):
            rig.zoom(float(m["zoom"]))
    elif t == "cam":
        if "mode" in m:
            rig.set_mode(m["mode"])
        if "focal" in m:
            rig.focal_t = max(8.0, min(300.0, float(m["focal"])))
        if "speed" in m:
            rig.speed = max(0.02, min(60.0, float(m["speed"])))
        if "fstop" in m:
            rig.fstop = max(0.0, float(m["fstop"]))
        if "focus" in m:
            rig.focus = max(0.02, float(m["focus"]))
        ctl.broadcast(dict(t="cam", cam=rig.state()))
    elif t == "goto":
        bm = st["bookmarks"][int(m["i"]) % len(st["bookmarks"])] if st["bookmarks"] else None
        if bm:
            foc = bm.get("focus")
            if isinstance(foc, (list, tuple)):
                foc = math.dist(bm["eye"], foc)
            rig.glide_to(bm["eye"], bm["tgt"], bm.get("f"), bm.get("fstop"), foc, float(m.get("secs", 1.8)))
    elif t == "bookmark":
        eye, tgt = rig.eye_target()
        d = [tgt[i] - eye[i] for i in range(3)]
        dist = rig.focus if rig.focus > 0.05 else 1.0
        bm = dict(name=m.get("name") or time.strftime("view %H:%M:%S"), eye=eye,
                  tgt=[eye[i] + d[i] * dist for i in range(3)], f=rig.focal, fstop=rig.fstop, focus=rig.focus)
        st["user_bm"].setdefault(st["scene"], []).append(bm)
        json.dump(st["user_bm"], open(BOOKMARKS_FILE, "w"), indent=1)
        st["bookmarks"] = scene_bookmarks(st["scene"])
        hello()
    elif t == "scene":
        open_scene(m.get("id"))
    elif t == "render":
        for k in ("mode", "dlss", "fg", "dof", "ev", "hero_spp", "bloom"):
            if k in m:
                R[k] = m[k]
        st["still"] = 0.0
        apply_render()
        ctl.broadcast(dict(t="render", render=R))
    elif t == "timeline":
        import omni.timeline

        tli = omni.timeline.get_timeline_interface()
        if m.get("play") is True:
            tli.play()
        elif m.get("play") is False:
            tli.pause()
        if "time" in m:
            tli.set_current_time(float(m["time"]))
    elif t == "shot":
        name = save_still()
        ctl.broadcast(dict(t="shot", url=f"/shots/{name}", name=name), cid)
    elif t == "ping":
        ctl.broadcast(dict(t="pong", c=m.get("c")), cid)
    elif t == "quit":
        st["quit"] = True


def gpu_line():
    try:
        import pynvml

        if not getattr(gpu_line, "h", None):
            pynvml.nvmlInit()
            gpu_line.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(gpu_line.h)
        ut = pynvml.nvmlDeviceGetUtilizationRates(gpu_line.h)
        return dict(used=round(mem.used / 2**30, 1), total=round(mem.total / 2**30, 1), util=ut.gpu)
    except Exception:
        return None


def main():
    first = args.scene or CFG.get("default_scene") or next(iter(SCENES))
    open_scene(first)
    last = time.perf_counter()
    frames, fps, fps_t, stat_t = 0, 0.0, last, 0.0
    hero_after = float(CFG.get("hero_after", 0.6))
    while app.is_running() and not st.get("quit"):
        now = time.perf_counter()
        dt, last = now - last, now
        while not ctl.inbox.empty():
            try:
                handle(*ctl.inbox.get_nowait())
            except Exception as e:  # a bad message must never take the viewer down
                print("[viewer] message error:", e, flush=True)
        if st["loading"]:
            msg, done, total = ctx.get_stage_loading_status()
            stage = ctx.get_stage()
            if stage and stage.GetRootLayer() and total == 0 and time.time() - st["loading_since"] > 1.0 \
                    and ctx.get_stage_state() == omni.usd.StageState.OPENED:
                finish_open()
            elif frames % 15 == 0:
                ctl.broadcast(dict(t="loading", scene=st["loading"], p=(done / total if total else 0.0), msg=msg))
        elif st["cam"] is not None:
            if rig.update(dt):
                push_camera()
                st["still"] = 0.0
            else:
                st["still"] += dt
            if R["mode"] == "auto":  # live renderer while moving, path tracer once the camera settles
                set_rendermode(HERO if st["still"] > hero_after else LIVE)
        app.update()
        frames += 1
        if now - fps_t >= 0.5:
            fps, fps_t = frames / (now - fps_t), now
            frames = 0
        if now - stat_t > 0.25 and ctl.n_clients:
            stat_t = now
            ctl.broadcast(dict(t="stats", fps=round(fps, 1), ms=round(dt * 1000, 1), cam=rig.state(),
                               rendermode="path traced" if st["rendermode"] == HERO else "real-time",
                               still=round(st["still"], 1), gpu=gpu_line() if int(now) % 2 == 0 else None))
        if ctl.n_clients:
            st["last_client"] = time.time()
        elif args.idle_quit and time.time() - st["last_client"] > args.idle_quit:
            print("[viewer] nobody watching; exiting to free the GPU", flush=True)
            break


try:
    main()
except BaseException:
    import traceback

    traceback.print_exc()
print("[viewer] exit", flush=True)
sys.stdout.flush()
os._exit(0)
