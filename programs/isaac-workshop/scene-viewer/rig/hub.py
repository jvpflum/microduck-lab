"""Project hub: an always-on, GPU-free front door for the scene viewer.

    python hub.py --config scenes.json

It serves the viewer page, lists the projects it finds (Omniverse USD and Blender files) under the configured
folders on this machine and on network shares, and starts the RTX viewer only when someone opens a project. The
viewer exits by itself when its page closes, so the GPU is only in use while someone is looking.

Standard library only. Listens on the address in the config (the rig's Tailscale address) and answers only the
networks in `allow`, because it can start GPU work and list file names. A web page on an allowed machine could still
make that machine's browser call us, so requests must also name the hub as their host and come from its own page.
"""
import argparse
import asyncio
import base64
import hashlib
import ipaddress
import json
import mimetypes
import os
import secrets
import shutil
import struct
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from browse import Browser, blend_thumbnail, projects, thumb_for  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(HERE, "scenes.json"))
args = ap.parse_args()
CFG = json.load(open(args.config))
HUB = CFG.get("hub", {})
HOST, PORT = HUB.get("host", "127.0.0.1"), int(HUB.get("port", 8210))
ALLOW = [ipaddress.ip_network(n) for n in HUB.get("allow", ["127.0.0.0/8"])]  # add the Mac in scenes.json
CLIENT = os.path.expandvars(HUB.get("client", os.path.join(HERE, "..", "client", "dist")))
WORK = os.path.expandvars(HUB.get("work", os.path.join(os.path.expanduser("~"), "mdview")))
CACHE = os.path.join(WORK, "cache")
THUMBS = os.path.join(CACHE, "thumbs")  # small previews; the viewer adds one the first time a file is opened
PY = os.path.expandvars(HUB.get("python", sys.executable))
BLENDER = os.path.expandvars(HUB.get("blender", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"))
PUBLIC_IP = HUB.get("public_ip", "")
NAMES = {HOST.lower(), "localhost", "127.0.0.1", *(n.lower() for n in HUB.get("names", []))}  # addresses the page is opened at
CTL = ("127.0.0.1", int(HUB.get("ctl_port", 8212)))
os.makedirs(THUMBS, exist_ok=True)

roots = list(CFG.get("browse_roots") or []) + list(HUB.get("roots", []))
BROWSER = Browser(roots, max_depth=int(CFG.get("browse_depth", 5)), skip=CFG.get("browse_skip", ()), blend=True)
PINNED = [os.path.abspath(os.path.expandvars(v["usd"])) for v in CFG.get("scenes", {}).values()]
TOKEN = secrets.token_hex(16)  # lets the hub, and only the hub, ask the viewer to open a path

S = dict(state="stopped", step="", project=None, title="", since=0.0, error="", proc=None)
LOCK = threading.Lock()


def log(*a):
    print(time.strftime("[hub %H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- GPU: what is using it, so nobody is surprised
HEAVY = {"blender", "python", "kit", "unrealeditor", "isaac-sim", "resolve", "afterfx"}


def gpu():
    out = dict(used=None, total=None, util=None, apps=[])
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        u, t, g = [float(x) for x in q.stdout.strip().splitlines()[0].split(",")]
        out.update(used=round(u / 1024, 1), total=round(t / 1024, 1), util=int(g))
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for ln in a.stdout.strip().splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) != 3:
                continue
            name = os.path.basename(parts[1].replace("\\", "/")).replace(".exe", "")
            if parts[2].replace(".", "").isdigit():
                out["apps"].append(dict(name=name, gb=round(float(parts[2]) / 1024, 1)))
            elif name.lower() in HEAVY:  # Windows hides per-app memory and lists every desktop app: name the known ones
                out["apps"].append(dict(name=name, gb=None))
        if os.name == "nt" and not out["apps"]:  # without admin rights the driver hides the names: ask Windows
            t = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=5,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
            names = {ln.split('","')[0].strip('"').replace(".exe", "") for ln in t.splitlines()}
            out["apps"] = [dict(name=n, gb=None) for n in sorted(names) if n.lower() in HEAVY - {"python"}]
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- Blender -> USD, cached by file and time
BLEND_EXPORT = os.path.join(HERE, "blend_export.py")


def blend_to_usd(path):
    key = hashlib.sha1(os.path.normcase(path).encode() + open(BLEND_EXPORT, "rb").read()).hexdigest()[:12]
    out_dir = os.path.join(CACHE, "blend", key)
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + ".usdc")
    if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(path):
        return out
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    part = out[:-5] + ".part.usdc"  # renamed when whole, so a cut-off export is never taken for the cached one
    if not os.path.isfile(BLENDER):
        raise RuntimeError("Blender isn't installed where the hub expects it (hub.blender in scenes.json)")
    t = time.time()
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "--disable-autoexec", path, "--python", BLEND_EXPORT, "--", part],
                       capture_output=True, text=True, timeout=int(HUB.get("blend_timeout", 900)), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if "USD_EXPORT_OK" not in r.stdout or not os.path.isfile(part):
        tail = (r.stdout + r.stderr).strip().splitlines()[-6:]
        raise RuntimeError("Blender couldn't export it: " + " | ".join(tail))
    os.replace(part, out)
    log(f"converted {os.path.basename(path)} in {time.time() - t:.0f}s")
    return out


# ---------------------------------------------------------------- the viewer process
def viewer_alive():
    import socket

    try:
        with socket.create_connection(CTL, timeout=0.5) as s:
            s.sendall(b"GET /health HTTP/1.0\r\n\r\n")
            return b"200" in s.recv(64)
    except OSError:
        return False


def send_viewer(msg):
    """One message to the viewer over its own WebSocket (client frames are masked, as the protocol requires)."""
    import socket

    key = base64.b64encode(os.urandom(16)).decode()
    with socket.create_connection(CTL, timeout=3) as s:
        s.sendall((f"GET / HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                   f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += s.recv(1024)
        data = json.dumps(msg).encode()
        mask = os.urandom(4)
        n = len(data)
        head = struct.pack(">BB", 0x81, 0x80 | n) if n < 126 else struct.pack(">BBH", 0x81, 0x80 | 126, n)
        s.sendall(head + mask + bytes(b ^ mask[i & 3] for i, b in enumerate(data)))
        time.sleep(0.2)
        s.sendall(struct.pack(">BB", 0x88, 0x80) + b"\0\0\0\0")


def start_viewer(path, title, fid):
    env = dict(os.environ, MDVIEW_THUMBS=THUMBS, OMNI_KIT_ACCEPT_EULA="YES", MDVIEW_TOKEN=TOKEN)
    cmd = [PY, "-u", os.path.join(HERE, "viewer_app.py"), "--config", args.config, "--open", path, "--open-title", title,
           "--open-id", fid]
    if PUBLIC_IP:
        cmd += ["--public-ip", PUBLIC_IP]
    logf = open(os.path.join(WORK, "viewer.log"), "w")
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.Popen(cmd, cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT, creationflags=flags)


def stop_viewer():
    p = S["proc"]
    if viewer_alive():
        try:
            send_viewer(dict(t="quit"))
        except OSError:
            pass
    if p is not None:
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            else:
                p.kill()
    S.update(state="stopped", proc=None, step="", project=None)


def open_project(item, title):
    """Runs on a worker thread: convert if it's a Blender file, then start the viewer or tell the running one."""
    try:
        path = BROWSER.path(item["id"])
        if not path:
            raise RuntimeError("that file is gone; rescan")
        if item["app"] == "blender":
            S.update(step="Converting the Blender file to USD (first time only)…")
            path = blend_to_usd(path)
        if viewer_alive():
            S.update(step="Opening in the running viewer…")
            send_viewer(dict(t="open_path", token=TOKEN, path=path, title=title, thumb=item["id"], blurb=f'{item["root"]} / {item["rel"]}'))
            S.update(state="running", step="")
            return
        S.update(step="Starting the RTX viewer on the GPU…")
        S["proc"] = start_viewer(path, title, item["id"])
        t0 = time.time()
        while time.time() - t0 < 180:
            if S["proc"].poll() is not None:
                raise RuntimeError("the viewer stopped while starting; see viewer.log on the rig")
            if viewer_alive():
                S.update(state="running", step="")
                return
            time.sleep(0.5)
        raise RuntimeError("the viewer took too long to start")
    except Exception as e:
        log("open failed:", e)
        S.update(state="error", error=str(e), step="")


def watchdog():
    """Notice when the viewer exits by itself (page closed, Done pressed), so the hub shows it as free."""
    while True:
        time.sleep(2)
        p = S["proc"]
        if S["state"] == "running" and not viewer_alive() and (p is None or p.poll() is not None):
            log("viewer exited; GPU free")
            S.update(state="stopped", proc=None, project=None)
        elif S["state"] == "stopped" and viewer_alive():  # started some other way (mdview)
            S.update(state="running")


# ---------------------------------------------------------------- HTTP
COVERS = {r["name"]: os.path.join(r["path"], r["cover"]) for r in BROWSER.roots if r.get("cover")}


def cover_of(p):
    """The picture chosen in the config for a root that is a single project."""
    c = COVERS.get(p["root"])
    return c if c and p["title"] == p["root"] and os.path.isfile(c) else None


def small(src, name):
    """A card-sized JPEG of a big picture, kept in the cache. Without Pillow the original is sent."""
    out = os.path.join(THUMBS, name + ".small.jpg")
    if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    try:
        from PIL import Image

        im = Image.open(src).convert("RGB")
        im.thumbnail((960, 960))
        im.save(out + ".part", "JPEG", quality=86)
        os.replace(out + ".part", out)
        return out
    except Exception as e:
        log("preview:", e)
        return src


def preview(fid):
    """(bytes, type) for a file's card, best first: the viewer's own picture, one saved by Kit, Blender or the Prop Maker."""
    for r in BROWSER.roots:
        if fid == "cover-" + hashlib.sha1(r["name"].encode()).hexdigest()[:12] and COVERS.get(r["name"]):
            src = COVERS[r["name"]]
            return (open(small(src, fid), "rb").read(), "image/jpeg") if os.path.isfile(src) else None
    p = BROWSER.path(fid)
    if not p:
        return None
    own = os.path.join(THUMBS, fid + ".png")
    src = own if os.path.isfile(own) else thumb_for(p)
    if src:
        f = small(src, fid)
        return open(f, "rb").read(), mimetypes.guess_type(f)[0] or "image/png"
    png = blend_thumbnail(p) if p.lower().endswith(".blend") else None
    return (png, "image/png") if png else None


def listing():
    files = BROWSER.listing()
    raw = {x["id"]: x for x in BROWSER.items}
    seen = {f[:-4] for f in os.listdir(THUMBS) if f.endswith(".png")}
    for f in files:
        f["thumb"] = f["thumb"] or f["id"] in seen
    with_paths = [dict(f, path=raw[f["id"]]["path"]) for f in files if f["id"] in raw]
    projs = [{k: v for k, v in p.items() if k != "key"} for p in projects(with_paths, PINNED)]
    for p in projs:
        if cover_of(p):
            p["thumb"] = "cover-" + hashlib.sha1(p["root"].encode()).hexdigest()[:12]
    return dict(projects=projs, files=files, roots=[dict(name=r["name"], host=r.get("host", "")) for r in BROWSER.roots],
                scanning=BROWSER.scanning, scanned_at=int(BROWSER.scanned_at))


def status():
    return dict(state=S["state"], step=S["step"], title=S["title"], error=S["error"], since=int(S["since"]),
                gpu=gpu(), public_ip=PUBLIC_IP)


def allowed(writer):
    peer = writer.get_extra_info("peername")
    try:
        ip = ipaddress.ip_address(peer[0])
    except (TypeError, ValueError):
        return False
    return any(ip in n for n in ALLOW)


def same_site(hdr, changes):
    """Refuse other web pages: the Host must be ours (DNS rebinding), and anything that acts must come from our page."""
    host = hdr.get("host", "").lower()
    if host.rsplit(":", 1)[0] not in NAMES:
        return False
    origin = hdr.get("origin", "").lower()
    return not changes or not origin or origin.split("://", 1)[-1] == host


async def respond(writer, code, body, ctype="application/json", extra=""):
    if isinstance(body, (dict, list)):
        body = json.dumps(body).encode()
    elif isinstance(body, str):
        body = body.encode()
    writer.write((f"HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                  f"Cache-Control: no-store\r\nConnection: close\r\n{extra}\r\n").encode() + body)
    try:
        await writer.drain()
    finally:
        writer.close()


async def pipe(head, reader, writer, path):
    """Hand a request to the viewer on loopback and copy bytes both ways (its WebSocket, its stills)."""
    try:
        br, bw = await asyncio.open_connection(*CTL)
    except OSError:
        return await respond(writer, "503 Service Unavailable", dict(error="viewer not running"))
    lines = head.decode("latin-1").split("\r\n")
    method, _, ver = lines[0].split(" ", 2)
    bw.write((f"{method} {path} {ver}\r\n" + "\r\n".join(lines[1:])).encode("latin-1"))

    async def copy(r, w):
        try:
            while True:
                d = await r.read(65536)
                if not d:
                    break
                w.write(d)
                await w.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            try:
                w.close()
            except Exception:
                pass

    await asyncio.gather(copy(reader, bw), copy(br, writer))


async def handle(reader, writer):
    try:
        head = await reader.readuntil(b"\r\n\r\n")
    except Exception:
        writer.close()
        return
    if not allowed(writer):
        return await respond(writer, "403 Forbidden", dict(error="not on the allowed networks"))
    first = head.split(b"\r\n", 1)[0].decode("latin-1")
    try:
        method, target, _ = first.split(" ", 2)
    except ValueError:
        writer.close()
        return
    path, _, query = target.partition("?")
    hdr = {k.strip().lower(): v.strip() for k, _, v in
           (ln.partition(":") for ln in head.decode("latin-1").split("\r\n")[1:] if ":" in ln)}
    if not same_site(hdr, method != "GET" or "upgrade" in hdr):
        return await respond(writer, "403 Forbidden", dict(error="open the hub at its own address"))
    body = b""
    if int(hdr.get("content-length", 0) or 0):
        body = await reader.readexactly(min(65536, int(hdr["content-length"])))

    if path == "/ctl":
        return await pipe(head, reader, writer, "/")
    if path.startswith("/v/"):
        return await pipe(head, reader, writer, path[2:])
    if path == "/api/projects":
        if "rescan=1" in query:
            BROWSER.scan_async(lambda: None)
        return await respond(writer, "200 OK", listing())
    if path == "/api/status":
        return await respond(writer, "200 OK", await asyncio.to_thread(status))
    if path.startswith("/api/thumb/"):
        pic = await asyncio.to_thread(preview, os.path.basename(path))
        if pic:
            return await respond(writer, "200 OK", *pic)
        return await respond(writer, "404 Not Found", dict(error="no preview"))
    if path == "/api/open" and method == "POST":
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            req = {}
        item = BROWSER.entry(str(req.get("id", "")))
        if not item:
            return await respond(writer, "404 Not Found", dict(error="unknown file"))
        with LOCK:
            if S["state"] in ("starting",):
                return await respond(writer, "409 Conflict", dict(error="already starting a project"))
            title = str(req.get("title") or item["title"])
            S.update(state="starting" if not viewer_alive() else "running", title=title, since=time.time(), error="",
                     project=item["id"], step="")
            if S["state"] == "starting":
                S["step"] = "Getting ready…"
        threading.Thread(target=open_project, args=(item, title), daemon=True).start()
        return await respond(writer, "200 OK", status())
    if path == "/api/stop" and method == "POST":
        await asyncio.to_thread(stop_viewer)
        return await respond(writer, "200 OK", status())
    # the page itself
    rel = "index.html" if path in ("/", "") else path.lstrip("/")
    fp = os.path.normpath(os.path.join(CLIENT, rel))
    if not fp.startswith(os.path.normpath(CLIENT) + os.sep) or not os.path.isfile(fp):
        fp = os.path.join(CLIENT, "index.html")
    if not os.path.isfile(fp):
        return await respond(writer, "500 Internal Server Error", "client not built: npm run build in client/", "text/plain")
    ctype = mimetypes.guess_type(fp)[0] or "application/octet-stream"
    return await respond(writer, "200 OK", open(fp, "rb").read(), ctype)


async def main():
    BROWSER.scan_async(lambda: log(f"scan: {len(BROWSER.items)} files in {len(BROWSER.roots)} folders"))
    threading.Thread(target=watchdog, daemon=True).start()

    def rescan():
        while True:
            time.sleep(int(HUB.get("rescan_minutes", 15)) * 60)
            BROWSER.scan_async(lambda: None)

    threading.Thread(target=rescan, daemon=True).start()
    while True:
        try:
            srv = await asyncio.start_server(handle, HOST, PORT)
            break
        except OSError as e:  # right after sign-in Tailscale may not have its address yet
            log("can't listen yet, trying again in 5 s:", e)
            await asyncio.sleep(5)
    log(f"project hub on http://{HOST}:{PORT}/ (allowing {', '.join(map(str, ALLOW))})")
    await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
