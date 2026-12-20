"""Microduck scene viewer: streams a live RTX view of a scene to a browser and lets the browser fly the camera.

    python viewer_app.py --config scenes.json [--scene xmas] [--public-ip 100.x.y.z]

Video goes over Kit's WebRTC livestream (NVENC, signalling 49100/tcp, media 47998/udp). Camera, scene and render
controls go over a small WebSocket on --ctl-port (default 8212), which also serves saved stills at /shots/<file>.
See ../README.md.
"""
import argparse
import ctypes
import json
import math
import os
import re
import sys
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(HERE, "scenes.json"))
ap.add_argument("--scene", default=None)
ap.add_argument("--open", default=None, help="open this USD file first (the project hub uses this)")
ap.add_argument("--open-title", default=None)
ap.add_argument("--open-id", default=None, help="the hub's id for that file, used to name its preview")
ap.add_argument("--public-ip", default=os.environ.get("MDVIEW_PUBLIC_IP", ""))
ap.add_argument("--ctl-port", type=int, default=int(os.environ.get("MDVIEW_CTL_PORT", "8212")))
ap.add_argument("--ctl-host", default=os.environ.get("MDVIEW_CTL_HOST", "127.0.0.1"),
                help="address the control channel listens on. It has no login, so keep it on loopback and reach it "
                     "through an SSH tunnel (mac/mdview does this)")
ap.add_argument("--width", type=int, default=2560)
ap.add_argument("--height", type=int, default=1440)
ap.add_argument("--idle-quit", type=float, default=float(os.environ.get("MDVIEW_IDLE_QUIT", "45")),
                help="exit this many seconds after the last browser tab closes, to give the GPU memory back "
                     "(long enough for a page reload; 0 = never)")
args, _ = ap.parse_known_args()

CFG = json.load(open(args.config))
SCENES = CFG["scenes"]
SHOTS_DIR = os.path.expandvars(CFG.get("shots_dir", os.path.join(HERE, "shots")))
os.makedirs(SHOTS_DIR, exist_ok=True)
BOOKMARKS_FILE = os.path.join(SHOTS_DIR, "bookmarks.json")

HERO_STEP = max(2, int(CFG.get("hero_step", 2)))  # path-traced samples added per frame

# RTX Real-Time 2.0 is the live navigation renderer; the path tracer is the hero renderer.
LIVE, HERO = CFG.get("live_rendermode", "RealTimePathTracing"), "PathTracing"

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({
    "width": args.width, "height": args.height, "window_width": args.width, "window_height": args.height,
    "headless": True, "hide_ui": True, "renderer": LIVE, "display_options": 0,
    # Load the livestream with the app, so its present/rate-limit defaults are in place before the renderer starts.
    "extra_args": [
        "--enable", "omni.kit.livestream.app",
        "--/exts/omni.kit.livestream.app/primaryStream/signalPort=49100",
        "--/exts/omni.kit.livestream.app/primaryStream/streamPort=47998",
        "--/exts/omni.kit.livestream.app/primaryStream/allowDynamicResize=true",
        "--/exts/omni.kit.livestream.app/primaryStream/enableEventTracing=false",
        "--/app/livestream/allowResize=true", "--/app/window/drawMouse=false",
        "--/rtx-transient/resourcemanager/enableTextureStreaming=false",
        "--/log/channels/omni.syntheticdata.plugin=fatal",  # logs one harmless error per frame while streaming
    ] + (["--/exts/omni.kit.livestream.app/primaryStream/publicIp=" + args.public_ip] if args.public_ip else []),
})

import carb  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.ui as ui  # noqa: E402
import omni.usd  # noqa: E402
import numpy as np  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade, UsdUtils, Vt  # noqa: E402

from browse import Browser, frame_bounds, thumb_for  # noqa: E402
from camera import CameraRig  # noqa: E402
from ctlserver import ControlServer  # noqa: E402
from nearby import bring_near, is_network  # noqa: E402

S = carb.settings.get_settings()
FILM_ISO = S.get("/rtx/post/tonemap/filmIso") or 100.0
BASE = {k: S.get(k) for v in SCENES.values() for k in v.get("settings", {})}  # one scene's look must not leak into the next


def enable(ext):
    mgr = omni.kit.app.get_app().get_extension_manager()
    ok = mgr.set_extension_enabled_immediate(ext, True)
    print(f"[viewer] extension {ext}: {'on' if ok else 'FAILED'}", flush=True)
    return ok


# ---- livestream (settings are passed on the command line above)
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

from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport_window  # noqa: E402


def clean_view():
    """The stock viewport, stripped to the picture: no padding, border, badges, axis or menu bar."""
    win = get_active_viewport_window()
    win.padding_x = win.padding_y = 0
    win.frame.set_style({"Window": {"border_width": 0, "border_radius": 0, "padding": 0, "margin": 0}})
    vid = win.viewport_api.id
    for k in ("hud", "guide/axis", "guide/grid", "guide/origin", "guide/selection", "scene/cameras", "scene/lights"):
        S.set(f"/persistent/app/viewport/{vid}/{k}/visible", False)
        S.set(f"/app/viewport/{vid}/{k}/visible", False)
    try:  # hide every overlay (units badge, manipulators, menus) except the rendered picture
        def walk(layer, depth=0):
            for sub in getattr(layer, "layers", None) or ():
                walk(sub, depth + 1)
            if depth and hasattr(layer, "visible") and not getattr(layer, "name", "").startswith("Render"):
                layer.visible = False

        walk(win._ViewportWindow__viewport_layers)
    except Exception as e:
        print("[viewer] overlay layers:", repr(e), flush=True)
    win.viewport_api.fill_frame = True  # render the window's own shape; the default is 16:9 with black bars beside it
    win.undock()  # docked, it sits 4 px down under an empty tab strip
    return win


VIEW = clean_view()


def fit_view():
    """Keep the viewport exactly as big as the streamed frame, whatever size the browser asks for."""
    w, h = ui.Workspace.get_main_window_width(), ui.Workspace.get_main_window_height()
    if w > 0 and h > 0 and (VIEW.width, VIEW.height, VIEW.position_x, VIEW.position_y) != (w, h, 0, 0):
        VIEW.position_x = VIEW.position_y = 0
        VIEW.width, VIEW.height = w, h


# Scene browser: every USD under these folders can be opened from the client. Default: the configured scenes' folders.
BROWSER = Browser(CFG.get("browse_roots") or sorted({os.path.dirname(os.path.expandvars(v["usd"])) for v in SCENES.values()}),
                  max_depth=int(CFG.get("browse_depth", 5)), skip=CFG.get("browse_skip", ()))


def _thumb(fid):
    p = BROWSER.path(fid)
    return thumb_for(p) if p else None


ctl = ControlServer(args.ctl_port, SHOTS_DIR, args.ctl_host, files={"/thumb/": _thumb})
ctl.start()
ctl.ready.wait(5)

CAM = "/Viewer/Cam"
rig = CameraRig()
ctx = omni.usd.get_context()

R = dict(  # render state the client can change
    mode=CFG.get("default_mode", "auto"),  # live | auto | pt
    dlss=int(CFG.get("dlss", 0)),  # 0 performance, 1 balanced, 2 quality, 3 auto
    fg=False, dof=False, ev=0.0, hero_spp=int(CFG.get("hero_spp", 256)), bloom=True,
)
st = dict(thumb=None, ev_base=0.0, scene=None, loading=None, loading_since=0.0, cam_op=None, cam=None, still=0.0, rendermode=None,
          swaps=[], hero_n=0, fstop_scale=100.0, up_y=False, last_client=time.time(), bookmarks=[], user_bm={}, timeline=None)


def load_user_bookmarks():
    try:
        return json.load(open(BOOKMARKS_FILE))
    except Exception:
        return {}


st["user_bm"] = load_user_bookmarks()


def scene_bookmarks(sid):
    """Shots from the render script's views file (in its camera parent's space), the config, and the user."""
    sc = SCENES[sid]
    out = []
    parent = ctx.get_stage().GetPrimAtPath(sc.get("views_parent", "/World"))
    m = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0) if parent else Gf.Matrix4d(1)

    def world(p):
        return list(m.Transform(Gf.Vec3d(*map(float, p)))) if isinstance(p, (list, tuple)) else p

    vf = sc.get("views")
    if vf and os.path.isfile(os.path.expandvars(vf)):
        views = json.load(open(os.path.expandvars(vf)))
        if isinstance(views, dict):  # {"name": {...}} as well as [{"name": ...}]
            views = [dict(v, name=k) for k, v in views.items()]
        for v in views:
            out.append(dict(name=v["name"], eye=from_stage(world(v["eye"])), tgt=from_stage(world(v["tgt"])),
                            f=v.get("f", 35), fstop=v.get("fstop", 0), focus=from_stage(world(v.get("focus")))))
    for v in sc.get("bookmarks", []):
        out.append(v)
    for v in st["user_bm"].get(sid, []):
        out.append(dict(v, user=True))
    return out


def set_rendermode(m):
    if st["rendermode"] == m:
        return
    for img, when_live in st["swaps"]:  # stand-ins for what the real-time renderer can't draw
        img.GetVisibilityAttr().Set("inherited" if when_live == (m == LIVE) else "invisible")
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
    # Never 1 sample per frame: at 1 the renderer does a whole 64-sample batch in one go after every restart, which
    # froze the Christmas scene for 1.5 to 3.4 s each time the camera stopped. At 2 the steps are about 0.1 s.
    S.set("/rtx/pathtracing/spp", HERO_STEP)
    S.set("/rtx/pathtracing/totalSpp", R["hero_spp"])
    S.set("/rtx/pathtracing/maxBounces", 8)
    S.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 12)
    S.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    S.set("/rtx/pathtracing/fireflyFilter/enabled", True)
    S.set("/rtx/pathtracing/adaptiveSampling/enabled", False)
    for k, v in SCENES.get(st["scene"] or "", {}).get("settings", {}).items():
        S.set(k, v)
    # the renderer ignores the camera's own exposure attribute (measured: no change from -10 to +10), so use the film speed
    iso = SCENES.get(st["scene"] or "", {}).get("settings", {}).get("/rtx/post/tonemap/filmIso", FILM_ISO)
    S.set("/rtx/post/tonemap/filmIso", float(iso) * 2.0 ** (float(R["ev"]) + st["ev_base"]))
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
    st["cam_op"] = cam.AddTransformOp(opSuffix="viewer")
    st["cam"] = cam
    VIEW.viewport_api.camera_path = CAM
    return cam


def to_stage(p):
    """Rig space (Z up) to stage space; a Y-up stage gets (x, y, z) -> (x, z, -y)."""
    return [p[0], p[2], -p[1]] if st["up_y"] else list(p)


def from_stage(p):
    return [p[0], -p[2], p[1]] if st["up_y"] and isinstance(p, (list, tuple)) else p


def push_camera():
    cam = st["cam"]
    if cam is None:
        return
    eye, tgt = (to_stage(p) for p in rig.eye_target())
    up = (0, 1, 0) if st["up_y"] else (0, 0, 1)
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*tgt), Gf.Vec3d(*up)).GetInverse()
    st["cam_op"].Set(m)
    cam.GetFocalLengthAttr().Set(float(rig.focal))
    if R["dof"] and rig.fstop > 0:
        cam.GetFStopAttr().Set(float(rig.fstop * st["fstop_scale"]))
        cam.GetFocusDistanceAttr().Set(float(max(0.02, rig.focus)))
    else:
        cam.GetFStopAttr().Set(0.0)


def thin_instances(stage, rule, around):
    """Level of detail for scattered instances inside shared (instanced) props. Session layer only: the scene file is
    never touched.

    rule = {"match": regex on the instanced prim's path, "instancer": child PointInstancer, "levels": [[metres, keep
    one in k], ...]}. Each prop/level pair becomes one shared prototype, so the copies stay instanced. The clumps that
    are kept grow to cover about the same area. The Christmas trees carry millions of snow clumps, and they alone took
    about 10 of 19 ms per frame.
    """
    pat, child = re.compile(rule["match"]), rule["instancer"]
    levels = rule.get("levels", [[2.5, 1], [5, 4], [10, 16], [1e9, 64]])
    rng, made, n_props = np.random.default_rng(7), {}, 0
    stage.OverridePrim("/ViewerLOD")  # an "over" is never drawn itself

    def proto(ref, k):
        key = (str(ref.assetPath), str(ref.primPath), k)
        if key in made:
            return made[key]
        path = f"/ViewerLOD/L{len(made)}"
        stage.OverridePrim(path).GetReferences().AddReference(ref)
        pi = UsdGeom.PointInstancer(stage.GetPrimAtPath(f"{path}/{child}"))
        idx = np.asarray(pi.GetProtoIndicesAttr().Get())
        n = len(idx)
        keep = min(n, max(300, n // k))
        sel = np.sort(rng.choice(n, keep, replace=False))
        pos, ori, scales = pi.GetPositionsAttr().Get(), pi.GetOrientationsAttr().Get(), pi.GetScalesAttr().Get()
        scales = np.asarray(scales, np.float32) if scales else np.ones((n, 3), np.float32)
        pi.GetProtoIndicesAttr().Set(Vt.IntArray.FromNumpy(idx[sel].astype(np.int32)))
        pi.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(np.asarray(pos, np.float32)[sel]))
        pi.GetScalesAttr().Set(Vt.Vec3fArray.FromNumpy(scales[sel] * min(3.0, math.sqrt(n / keep))))
        if ori:
            pi.GetOrientationsAttr().Set(type(ori)([ori[int(i)] for i in sel]))
        made[key] = path
        return path

    for prim in [p for p in stage.Traverse() if p.IsInstance() and pat.search(str(p.GetPath()))]:
        c = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()
        d = math.hypot(c[0] - around[0], c[1] - around[1])
        k = next((k for lim, k in levels if d <= lim), levels[-1][1])
        refs = [x for spec in prim.GetPrimStack() for x in spec.referenceList.GetAddedOrExplicitItems()]
        if k > 1 and len(refs) == 1:
            prim.GetReferences().SetReferences([Sdf.Reference("", proto(refs[0], k))])
            n_props += 1
    print(f"[viewer] lighter copies for {n_props} distant props, {len(made)} prototypes", flush=True)


def live_water(stage, src, name, look):
    """The live_water.mdl stand-in, fed with the textures and tiling of the sea material bound to src."""
    bound = UsdShade.MaterialBindingAPI(src).ComputeBoundMaterial()[0]
    real = next((UsdShade.Shader(p) for p in Usd.PrimRange(bound.GetPrim()) if p.IsA(UsdShade.Shader)), None)
    mat = UsdShade.Material.Define(stage, f"/Viewer/{name}Mat")
    sh = UsdShade.Shader.Define(stage, f"/Viewer/{name}Mat/Shader")
    sh.SetSourceAsset(Sdf.AssetPath(os.path.join(HERE, "live_water.mdl").replace("\\", "/")), "mdl")
    sh.SetSourceAssetSubIdentifier("LiveWater", "mdl")
    for k in ("lace", "ripple", "bubble", "silt_col", "ripple_strength", "lace_tile", "ripple_tile"):
        inp = real.GetInput(k) if real else None
        v = inp.Get() if inp else None
        if v is None:
            continue
        if isinstance(v, Sdf.AssetPath):  # textures are relative to the scene's own layer, not to ours
            v = Sdf.AssetPath(v.resolvedPath or v.path)
        new = sh.CreateInput(k, inp.GetTypeName())
        new.Set(v)
        if inp.GetAttr().GetColorSpace():
            new.GetAttr().SetColorSpace(inp.GetAttr().GetColorSpace())
    for k, v in look.items():
        if isinstance(v, (list, tuple)):
            sh.CreateInput(k, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*v))
        else:
            sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(v))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def make_swaps(stage, cfg):
    """Real-time stand-ins, on the session layer. The real-time renderer draws deep water nearly black and thin water over
    sand fully black, so while the camera moves each "water" mesh ({path: {material inputs}}) shows a twin with an ordinary
    glossy material, and "hide" prims are left out. The path tracer always gets the real thing. Twins share their geometry
    with the original, and showing one instead of the other takes under 0.1 s where rebinding materials takes 0.3 s."""
    out = []
    for path in cfg.get("hide", []):
        out.append((UsdGeom.Imageable(stage.GetPrimAtPath(path)), False))
    for i, (path, look) in enumerate(cfg.get("water", {}).items()):
        src = stage.GetPrimAtPath(path)
        if not src:
            print(f"[viewer] live_swap: no prim {path}", flush=True)
            continue
        mat = live_water(stage, src, f"Water{i}", look)
        holder = UsdGeom.Xform.Define(stage, f"/Viewer/Water{i}")
        holder.AddTransformOp().Set(UsdGeom.Xformable(src.GetParent()).ComputeLocalToWorldTransform(0))
        twin = stage.DefinePrim(f"/Viewer/Water{i}/Mesh", src.GetTypeName())
        twin.GetReferences().AddInternalReference(path)
        UsdShade.MaterialBindingAPI.Apply(twin).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
        if look.get("sheet", 1.0) < 1.0:
            UsdGeom.PrimvarsAPI(twin).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
        out += [(UsdGeom.Imageable(src), False), (UsdGeom.Imageable(twin), True)]
    return out


def scene_list():
    return [dict(id=k, name=v.get("name", k), blurb=v.get("blurb", ""), browsed=bool(v.get("browsed")))
            for k, v in SCENES.items() if not v.get("browsed") or k == st["scene"] or k == st["loading"]]


def send_browse(cid=None):
    ctl.broadcast(dict(t="browse", items=BROWSER.listing(), roots=[r["name"] for r in BROWSER.roots],
                       scanning=BROWSER.scanning, scanned_at=int(BROWSER.scanned_at)), cid)


def open_path(path, title=None, blurb="", thumb=None):
    """Open any USD file by path. Only the hub may ask for this (it holds the token), never the browser. `thumb` is the
    hub's id for it: the first finished picture of the opening shot becomes its card's preview."""
    path = os.path.abspath(path)
    folder = os.environ.get("MDVIEW_THUMBS", "")
    ok = folder and thumb and re.fullmatch(r"[0-9a-f]{12}", thumb) and not os.path.isfile(os.path.join(folder, thumb + ".png"))
    st["thumb"] = os.path.join(folder, thumb + ".png") if ok else None
    for k, v in SCENES.items():
        if not v.get("browsed") and os.path.normcase(os.path.abspath(os.path.expandvars(v["usd"]))) == os.path.normcase(path):
            return open_scene(k)
    from browse import file_id

    sid = "file-" + file_id(path)
    SCENES[sid] = dict(name=title or os.path.splitext(os.path.basename(path))[0].replace("_", " "), blurb=blurb,
                       usd=path, browsed=True)
    open_scene(sid)


def open_file(fid):
    e = BROWSER.entry(fid)
    if not e:
        ctl.broadcast(dict(t="toast", msg="That file is no longer in the list; rescanning", bad=True))
        BROWSER.scan_async(send_browse)
        return
    for k, v in SCENES.items():  # a configured scene keeps its shots and settings
        if not v.get("browsed") and os.path.normcase(os.path.abspath(os.path.expandvars(v["usd"]))) == os.path.normcase(e["path"]):
            return open_scene(k)
    st["thumb"] = None  # opened from the Browse panel: not the hub's file
    sid = "file-" + fid
    SCENES[sid] = dict(name=e["title"], blurb=f'{e["root"]} / {e["rel"]}', usd=e["path"], browsed=True)
    open_scene(sid)


def hello(cid=None):
    ctl.broadcast(dict(t="hello", scenes=scene_list(), scene=st["scene"], bookmarks=st["bookmarks"], render=R,
                       cam=rig.state(), timeline=st["timeline"]), cid)


NET_CACHE = os.path.join(os.path.expanduser("~"), "mdview", "cache", "net")


def dependencies(path):
    """Every layer and texture a scene uses; a .usdz carries its own."""
    if path.lower().endswith(".usdz"):
        return []
    layers, assets, _ = UsdUtils.ComputeAllDependencies(path)
    return [x.realPath for x in layers if x.realPath] + [str(a) for a in assets]


def open_scene(sid):
    if sid not in SCENES or st["loading"]:
        return
    path = os.path.expandvars(SCENES[sid]["usd"])
    print(f"[viewer] opening {sid}: {path}", flush=True)
    st.update(loading=sid, loading_since=time.time(), cam=None, cam_op=None, swaps=[])
    ctl.broadcast(dict(t="loading", scene=sid, p=0.0, msg="Opening " + SCENES[sid].get("name", sid)))
    for k, v in BASE.items():
        if v is not None:
            S.set(k, v)
    import asyncio

    st["prev_scene"] = st["scene"] if st["scene"] != sid else st.get("prev_scene")

    def done(fut):
        try:
            ok, err = fut.result()
        except Exception as e:
            ok, err = False, repr(e)
        if not ok:
            st["load_error"] = err or "could not open the file"

    async def go():
        near = path
        if is_network(path):
            st["copying"] = True
            ctl.broadcast(dict(t="loading", scene=sid, p=0.0, msg="Copying it from the network"))
            try:
                near = await asyncio.get_event_loop().run_in_executor(None, bring_near, path, NET_CACHE, dependencies)
            except Exception as e:  # still worth showing, if only without its textures
                print("[viewer] network copy:", repr(e), flush=True)
            finally:
                st["copying"] = False
                st["loading_since"] = time.time()
        return await ctx.open_stage_async(near)

    asyncio.ensure_future(go()).add_done_callback(done)


def finish_open():
    sid = st["loading"]
    sc = SCENES[sid]
    stage = ctx.get_stage()
    st.update(scene=sid, loading=None, rendermode=None, swaps=[], ev_base=0.0, up_y=UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y)
    make_camera(stage)
    st["swaps"] = make_swaps(stage, sc.get("live_swap", {}))
    st["bookmarks"] = scene_bookmarks(sid)
    home = sc.get("home") or (st["bookmarks"][0] if st["bookmarks"] else None)
    speed = sc.get("speed")
    if home is None or sc.get("browsed"):  # no shots: frame the whole scene, and size speed and clipping to it
        fb = auto_frame(stage)
        if sc.get("browsed"):  # the file's own cameras know where to look, above all indoors
            st["bookmarks"] = file_cameras(stage, fb["speed"] * 6, fb["tgt"]) + st["bookmarks"]
            home = st["bookmarks"][0] if st["bookmarks"] else None
            if home:  # shots from inside: move at about walking pace, more only where the place is really large
                walk = 1.5 / (UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
                speed = speed or min(fb["speed"], max(walk, fb["speed"] * 6 / 25))
            if has_lights(stage):
                # Blender's lights are in watts, where 1 is white; Omniverse expects about 1000 nits for that
                if from_blender(stage):
                    st["ev_base"] = 10.0 + float(stage.GetRootLayer().customLayerData.get("blenderExposure", 0.0))
            else:
                add_lights(stage)
                ctl.broadcast(dict(t="toast", msg="This file has no lights, so the viewer added its own"))
        home = home or fb
        speed = speed or fb["speed"]
        st["cam"].GetClippingRangeAttr().Set(Gf.Vec2f(fb["near"], fb["far"]))
        if not any(b.get("name") == "whole scene" for b in st["bookmarks"]):
            whole = dict(name="whole scene", eye=fb["eye"], tgt=fb["tgt"], f=35, fstop=0)
            st["bookmarks"].insert(min(len(st["bookmarks"]), 8), whole)  # within reach of the 1-9 keys
    for rule in sc.get("thin", []):
        thin_instances(stage, rule, home["tgt"])
    rig.__init__(home["eye"], home["tgt"], home.get("f", 35), speed or 1.0)
    rig.fstop = float(home.get("fstop", 0) or 0)
    if isinstance(home.get("focus"), (list, tuple)):
        rig.focus = math.dist(home["eye"], home["focus"])
    st["fstop_scale"] = UsdGeom.GetStageMetersPerUnit(stage) / 0.01  # USD lens units assume centimetres
    tl = None
    if sc.get("timeline") and stage.GetEndTimeCode() > stage.GetStartTimeCode():
        tl = dict(start=stage.GetStartTimeCode(), end=stage.GetEndTimeCode(), fps=stage.GetTimeCodesPerSecond())
    st["timeline"] = tl
    apply_render()
    push_camera()
    print(f"[viewer] scene {sid} ready in {time.time() - st['loading_since']:.0f}s", flush=True)
    # The next frame can take minutes while new materials compile. Keep the page's loading screen up until it is drawn.
    st["warming"] = 3
    ctl.broadcast(dict(t="loading", scene=sid, p=0.0, msg="Preparing materials. The first time can take a couple of minutes"))


def file_cameras(stage, radius, middle):
    """The file's own cameras as shots, the one it was saved looking through first."""
    bound = (stage.GetRootLayer().customLayerData.get("cameraSettings") or {}).get("boundCamera")
    out = []
    for prim in stage.Traverse():
        path = prim.GetPath().pathString
        if not prim.IsA(UsdGeom.Camera) or path.startswith(("/Viewer", "/OmniverseKit_")):
            continue
        if UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.EarliestTime()) == Gf.Matrix4d(1):
            continue  # never placed: a render script moves it, and the origin is usually inside something
        c = UsdGeom.Camera(prim).GetCamera(Usd.TimeCode.EarliestTime())
        eye, fwd = c.frustum.position, c.frustum.ComputeViewDirection()
        if math.dist(from_stage(list(eye)), middle) > 20 * radius:
            continue  # lost: it would show nothing
        d = c.focusDistance if 0.02 * radius < c.focusDistance < 2 * radius else 0.5 * radius
        out.append((path != bound, dict(
            name=prim.GetName().replace("_", " "), eye=from_stage(list(eye)), tgt=from_stage(list(eye + fwd * d)),
            f=round(c.focalLength * 36.0 / max(1e-6, c.horizontalAperture), 1), fstop=0)))
    return [b for _, b in sorted(out, key=lambda x: x[0])][:12]


def from_blender(stage):
    return stage.GetRootLayer().documentation.startswith("Blender")


def has_lights(stage):
    """Blender always writes its world as a dome, often near black, so there only lamps count."""
    return any(p.HasAPI(UsdLux.LightAPI) and not (from_blender(stage) and p.IsA(UsdLux.DomeLight))
               for p in stage.Traverse(Usd.TraverseInstanceProxies()))


def add_lights(stage):
    """Soft sky plus a sun, in the session layer like the camera, so the file itself is never changed."""
    UsdLux.DomeLight.Define(stage, "/Viewer/Sky").CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/Viewer/Sun")
    sun.CreateIntensityAttr(1800.0)
    sun.CreateAngleAttr(2.0)
    x = UsdGeom.Xformable(sun)
    if st["up_y"]:
        x.AddRotateXYZOp().Set(Gf.Vec3f(-50, -35, 0))
    else:
        x.AddRotateXYZOp().Set(Gf.Vec3f(40, 0, -35))


def auto_frame(stage):
    """Bounds of everything visible, ignoring huge ground planes and domes that would push the camera miles out."""
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, True)
    lenient = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, True, True)  # doesn't read visibility

    def bound(prim):
        for c in (cache, lenient):  # one malformed visibility attribute anywhere below makes the first one raise
            try:
                return c.ComputeWorldBound(prim).ComputeAlignedRange()
            except Exception as e:
                print(f"[viewer] bounds of {prim.GetPath()}: {str(e).strip()[:160]}", flush=True)
        return Gf.Range3d()

    root = stage.GetDefaultPrim() or stage.GetPseudoRoot()
    boxes = []
    for child in root.GetChildren() or [root]:
        if child.GetPath().pathString.startswith("/Viewer"):
            continue
        r = bound(child)
        if not r.IsEmpty():
            boxes.append((r, child))
    sizes = sorted((r.GetSize().GetLength() for r, _ in boxes))
    cap = sizes[len(sizes) // 2] * 25 if sizes else 0  # drop anything 25x bigger than the median top-level prim
    lo, hi = [1e30] * 3, [-1e30] * 3
    for r, _ in boxes:
        if len(boxes) > 2 and r.GetSize().GetLength() > cap:
            continue
        lo = [min(lo[i], r.GetMin()[i]) for i in range(3)]
        hi = [max(hi[i], r.GetMax()[i]) for i in range(3)]
    if lo[0] > hi[0]:
        lo, hi = [-1, -1, 0], [1, 1, 1]
    return frame_bounds(lo, hi, z_up=not st["up_y"])


def save_still():
    name = time.strftime("view-%Y%m%d-%H%M%S") + ".png"
    capture_viewport_to_file(VIEW.viewport_api, os.path.join(SHOTS_DIR, name))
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
    elif t == "browse":
        if m.get("rescan") or not BROWSER.scanned_at:
            BROWSER.scan_async(send_browse)
        send_browse(cid)
    elif t == "open":
        open_file(str(m.get("id", "")))
    elif t == "open_path":
        tok = os.environ.get("MDVIEW_TOKEN", "")
        if tok and m.get("token") == tok and isinstance(m.get("path"), str):
            open_path(m["path"], m.get("title"), m.get("blurb", ""), str(m.get("thumb", "")))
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
        ctl.broadcast(dict(t="stopped", why="closed from the browser"))
        st["quit"] = True


class Gpu:
    """GPU memory and load straight from the driver's NVML library, so nothing has to be installed."""

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    def __init__(self):
        try:
            self.lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")
            self.h = ctypes.c_void_p()
            self.ok = self.lib.nvmlInit_v2() == 0 and self.lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.h)) == 0
        except OSError:
            self.ok = False

    def read(self):
        if not self.ok:
            return None
        m, u = self.Mem(), self.Util()
        if self.lib.nvmlDeviceGetMemoryInfo(self.h, ctypes.byref(m)) or \
                self.lib.nvmlDeviceGetUtilizationRates(self.h, ctypes.byref(u)):
            return None
        return dict(used=round(m.used / 2**30, 1), total=round(m.total / 2**30, 1), util=u.gpu)


GPU = Gpu()


def main():
    if args.open:
        open_path(args.open, args.open_title, thumb=args.open_id)
    else:
        open_scene(args.scene or CFG.get("default_scene") or next(iter(SCENES)))
    BROWSER.scan_async(lambda: ctl.n_clients and send_browse())
    last = time.perf_counter()
    frames, fps, fps_t, stat_t, worst = 0, 0.0, last, 0.0, 0.0
    hero_after = float(CFG.get("hero_after", 0.6))
    while app.is_running() and not st.get("quit"):
        now = time.perf_counter()
        dt, last = now - last, now
        worst = max(worst, dt)
        if dt > 0.25:
            print(f"[viewer] slow frame {dt * 1000:.0f} ms, {st['rendermode']}, still {st['still']:.2f}", flush=True)
        while not ctl.inbox.empty():
            try:
                handle(*ctl.inbox.get_nowait())
            except Exception as e:  # a bad message must never take the viewer down
                print("[viewer] message error:", e, flush=True)
        if st.get("copying"):
            pass  # the old scene is still up; its state says nothing about the new one
        elif st["loading"] and (st.get("load_error") or time.time() - st["loading_since"] > float(CFG.get("load_timeout", 600))):
            err, bad = st.pop("load_error", None) or "timed out", st["loading"]
            print(f"[viewer] could not open {bad}: {err}", flush=True)
            ctl.broadcast(dict(t="toast", msg=f"Couldn't open {SCENES[bad].get('name', bad)}: {err}", bad=True))
            st["loading"] = None
            back = st.get("prev_scene") or next(k for k, v in SCENES.items() if not v.get("browsed"))
            if back == bad:
                raise RuntimeError(f"{bad} does not open and there is nothing to go back to")
            st["scene"] = None
            open_scene(back)
        elif st["loading"]:
            msg, done, total = ctx.get_stage_loading_status()
            stage = ctx.get_stage()
            if stage and stage.GetRootLayer() and total == 0 and time.time() - st["loading_since"] > 1.0 \
                    and ctx.get_stage_state() == omni.usd.StageState.OPENED:
                sid = st["loading"]
                try:
                    finish_open()
                except Exception as e:  # an odd file must not take the viewer down: go back to the last good scene
                    import traceback

                    traceback.print_exc()
                    st.update(loading=sid, cam=None, load_error=(str(e).strip() or repr(e)).splitlines()[0][:200])
            elif frames % 15 == 0:
                ctl.broadcast(dict(t="loading", scene=st["loading"], p=(done / total if total else 0.0), msg=msg))
        elif st["cam"] is not None:
            if rig.update(dt):
                push_camera()
                st["still"] = 0.0
                if time.time() - st["loading_since"] > 5 and st["hero_n"]:
                    st["thumb"] = None  # moved away before the opening shot was finished
            else:
                st["still"] += dt
            if R["mode"] == "auto":  # live renderer while moving, path tracer once the camera settles
                set_rendermode(HERO if st["still"] > hero_after else LIVE)
        fit_view()
        app.update()
        frames += 1
        if st.get("warming"):
            st["warming"] -= 1
            if not st["warming"]:
                print(f"[viewer] first picture of {st['scene']} after {time.time() - st['loading_since']:.0f}s", flush=True)
                hello()
        st["hero_n"] = st["hero_n"] + 1 if st["rendermode"] == HERO and st["still"] > 0 else 0
        if st["thumb"] and not st["loading"] and st["hero_n"] * HERO_STEP >= min(64, R["hero_spp"]):
            capture_viewport_to_file(VIEW.viewport_api, st["thumb"])
            st["thumb"] = None
        if now - fps_t >= 0.5:
            fps, fps_t = frames / (now - fps_t), now
            frames = 0
        if now - stat_t > 0.25 and ctl.n_clients:
            stat_t = now
            ctl.broadcast(dict(t="stats", fps=round(fps, 1), ms=round(dt * 1000, 1), cam=rig.state(),
                               rendermode="path traced" if st["rendermode"] == HERO else "real-time",
                               refined=round(min(1.0, st["hero_n"] * HERO_STEP / max(1, R["hero_spp"])), 2),
                               worst=round(worst * 1000), gpu=GPU.read()))
            worst = 0.0
        if ctl.n_clients:
            st["last_client"] = time.time()
            st["seen"] = True
        elif args.idle_quit and time.time() - st["last_client"] > (args.idle_quit if st.get("seen") else max(180, args.idle_quit)):
            print("[viewer] nobody watching; exiting to free the GPU", flush=True)
            break
    time.sleep(0.3)  # let the goodbye reach the page


try:
    main()
except BaseException:
    import traceback

    traceback.print_exc()
print("[viewer] exit", flush=True)
sys.stdout.flush()
os._exit(0)
