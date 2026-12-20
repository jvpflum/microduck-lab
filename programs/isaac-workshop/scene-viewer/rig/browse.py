"""Scene browser: finds the USD files under the configured folders on the rig, so the viewer can open any of them.

Pure Python (no Kit), so it is unit tested anywhere. Only files found by a scan can be opened: the client sends an
id from the list, never a path, so the control channel can't be used to read arbitrary files.
"""
import hashlib
import os
import re
import threading
import time

USD_EXT = (".usd", ".usda", ".usdc", ".usdz")
BLEND_EXT = (".blend",)  # opened by converting to USD with headless Blender (see hub.py)
SKIP_DIRS = {
    ".git", ".thumbs", "__pycache__", "node_modules", "textures", "texture", "materials", "mdl", "cache", ".cache",
    "out", "shots", "frames", "render", "renders", "venv", ".venv", "site-packages", "extscache", "kit",
}
SCENE_WORDS = ("scene", "stage", "world", "level", "env", "twin", "room", "house", "workshop")
GENERIC = {"scene", "stage", "world", "workshop", "house", "room", "look", "set", "water", "main", "fit"}
PART_DIRS = {"props", "prop", "assets", "parts", "layers", "sublayers", "payloads"}  # building blocks, whatever their size or name


def file_id(path):
    return hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode()).hexdigest()[:12]


def kind_of(name, size, depth, folders=()):
    """'scene' for things worth flying through, 'asset' for props and parts. A guess; the client can show both."""
    if any(f.lower() in PART_DIRS for f in folders):
        return "asset"
    low = name.lower()
    if any(w in low for w in SCENE_WORDS) or size > 8 * 2**20 or depth == 0 and size > 512 * 2**10:
        return "scene"
    return "asset"


def title_of(stem, root):
    """'scene' says nothing in a list of scenes: such names get their folder's name in front."""
    t = stem.replace("_", " ").strip()
    return f"{root} \u00b7 {t}" if t.lower() in GENERIC or t.lower().split()[0] in ("scene", "set") else t


def thumb_for(path):
    """Kit saves a preview next to a file it saved: <dir>/.thumbs/256x256/<file>.png. The Prop Maker keeps the
    picture a model was made from beside it: <name>_picture.png."""
    d, f = os.path.split(path)
    p = os.path.join(d, os.path.splitext(f)[0] + "_picture.png")
    if os.path.isfile(p):
        return p
    for sub in ("256x256", "512x512", ""):
        p = os.path.join(d, ".thumbs", sub, f + ".png")
        if os.path.isfile(p):
            return p
    return None


class Browser:
    def __init__(self, roots, max_depth=5, max_files=4000, skip=(), blend=False):
        # roots: [{"path": ..., "name": ...}] or plain paths
        self.roots = [r if isinstance(r, dict) else {"path": r} for r in roots]
        for r in self.roots:
            r["path"] = os.path.abspath(os.path.expandvars(os.path.expanduser(r["path"])))
            r.setdefault("name", os.path.basename(r["path"].rstrip("\\/")) or r["path"])
        self.max_depth, self.max_files = max_depth, max_files
        self.exts = USD_EXT + (BLEND_EXT if blend else ())
        self.skip = SKIP_DIRS | {s.lower() for s in skip}  # folder names to leave out, e.g. big asset libraries
        self.items, self.by_id = [], {}
        self.scanned_at = 0.0
        self.scanning = False
        self._lock = threading.Lock()

    def scan(self):
        items = []
        for r in self.roots:
            base = r["path"]
            if not os.path.isdir(base):
                continue
            if items and not self.scanned_at:  # first scan: show what is found so far, a network share can take minutes
                self._publish(items)
            favourite = r.get("open", "").replace("\\", "/").lower()
            for d, dirs, files in os.walk(base):
                depth = os.path.relpath(d, base).count(os.sep) + (0 if d == base else 1)
                dirs[:] = sorted(x for x in dirs if x.lower() not in self.skip and not x.startswith("."))
                if depth >= self.max_depth:
                    dirs[:] = []
                for f in sorted(files):
                    if not f.lower().endswith(self.exts):
                        continue
                    p = os.path.join(d, f)
                    try:
                        s = os.stat(p)
                    except OSError:
                        continue
                    rel = os.path.relpath(p, base)
                    items.append(dict(
                        id=file_id(p), path=p, root=r["name"], rel=rel.replace("\\", "/"),
                        name=os.path.splitext(f)[0], title=title_of(os.path.splitext(f)[0], r["name"]), ext=os.path.splitext(f)[1][1:].lower(), size=s.st_size,
                        mtime=int(s.st_mtime), kind=kind_of(f, s.st_size, depth, rel.split(os.sep)[:-1]), thumb=thumb_for(p) is not None,
                        host=r.get("host", ""), app="blender" if f.lower().endswith(BLEND_EXT) else "omniverse",
                        one=bool(r.get("one")), favourite=rel.replace("\\", "/").lower() == favourite,
                    ))
                    if f.lower().endswith(BLEND_EXT) and not any(x.lower() in PART_DIRS for x in rel.split(os.sep)[:-1]):
                        items[-1]["kind"] = "scene"  # a .blend is a whole project file, whatever its size
                    if f.lower().endswith(BLEND_EXT) and not items[-1]["thumb"]:
                        items[-1]["thumb"] = blend_has_thumb(p)
                    if len(items) >= self.max_files:
                        break
                if len(items) >= self.max_files:
                    break
        items = self._publish(items)
        self.scanned_at = time.time()
        return items

    def _publish(self, items):
        items = sorted(items, key=lambda x: (x["kind"] != "scene", -x["mtime"]))
        with self._lock:
            self.items = items
            self.by_id = {x["id"]: x for x in items}
        return items

    def scan_async(self, done):
        if self.scanning:
            return
        self.scanning = True

        def run():
            try:
                self.scan()
            finally:
                self.scanning = False
                done()

        threading.Thread(target=run, daemon=True, name="viewer-browse").start()

    def listing(self):
        """What the client sees: no absolute paths, which would reveal the rig's folder layout to the page."""
        with self._lock:
            return [{k: v for k, v in x.items() if k != "path"} for x in self.items]

    def path(self, fid):
        with self._lock:
            x = self.by_id.get(fid)
        return x["path"] if x else None

    def entry(self, fid):
        with self._lock:
            return self.by_id.get(fid)


def frame_bounds(lo, hi, z_up=True):
    """A pleasing three-quarter home view for a scene with no shots: from the front-left, 25 degrees up,
    far enough back to see the whole thing, plus a travel speed that suits its size. Rig space is Z up."""
    import math

    c = [(a + b) / 2 for a, b in zip(lo, hi)]
    ext = [max(1e-6, b - a) for a, b in zip(lo, hi)]
    if not z_up:  # stage Y up -> rig Z up
        c = [c[0], -c[2], c[1]]
        ext = [ext[0], ext[2], ext[1]]
    r = 0.5 * math.sqrt(ext[0] ** 2 + ext[1] ** 2 + ext[2] ** 2)
    d = r / math.tan(math.radians(20)) * 0.85  # ~40 degree field at 35 mm
    yaw, el = math.radians(60), math.radians(25)  # camera sits front-left (-Y side), like the film shots
    eye = [c[0] + d * math.cos(el) * math.cos(yaw + math.pi), c[1] + d * math.cos(el) * math.sin(yaw + math.pi),
           c[2] + d * math.sin(el)]
    tgt = [c[0], c[1], c[2] - ext[2] * 0.1]
    return dict(eye=eye, tgt=tgt, f=35, speed=max(1e-3, r / 6), near=max(1e-4, r * 2e-4), far=r * 60)


# ---------------------------------------------------------------- projects: folders of files, the unit people think in

def project_key(item):
    """Files straight in a root form one project (the root); files further down belong to the root's subfolder."""
    parts = item["rel"].split("/")
    if item.get("one"):  # the config says this folder is a single project, however it is laid out
        return item["root"]
    if len(parts) > 1 and parts[0].lower() not in PART_DIRS:
        return item["root"] + "/" + parts[0]
    if item.get("app") == "blender":  # loose .blend files are each a project of their own
        return item["root"] + "/" + item["name"]
    return item["root"]


def projects(items, pinned=()):
    """Group files into projects and pick the file to open for each: a configured scene, then a viewer bake, then a
    real scene over a part, then the biggest, newest. A root can name its own with "open". Configured scenes come first, then the most recently touched."""
    pinned = {os.path.normcase(p) for p in pinned}
    groups = {}
    for it in items:
        groups.setdefault(project_key(it), []).append(it)
    out = []
    for key, files in groups.items():
        def score(x):
            return (bool(x.get("favourite")), os.path.normcase(x.get("path", "")) in pinned, "viewer" in x["name"].lower(), x["kind"] == "scene",
                    x["app"] == "omniverse", x["size"], x["mtime"])
        best = max(files, key=score)
        if best["kind"] != "scene" and len(files) > 1 and not any(f["kind"] == "scene" for f in files):
            pass  # a folder of parts only is still worth listing, opened at its biggest part
        root, _, sub = key.partition("/")
        sub = re.sub(r"[ _-]\d{8}-\d{6}(-[0-9a-f]{4,})?$", "", sub)  # a maker's time stamp and run id
        title = sub.replace("_", " ").replace("-", " ").strip() if sub else root
        if sub and title.lower() in GENERIC:
            title = f"{root} \u00b7 {title}"
        out.append(dict(
            id=file_id(key), key=key, title=title, root=root, host=best.get("host", ""), best=best["id"],
            best_title=best["title"], files=len(files), scenes=sum(f["kind"] == "scene" for f in files),
            apps=sorted({f["app"] for f in files}), mtime=max(f["mtime"] for f in files),
            thumb=next((f["id"] for f in sorted(files, key=score, reverse=True) if f["thumb"]), None),
            pinned=os.path.normcase(best.get("path", "")) in pinned,
        ))
    out.sort(key=lambda p: (not p["pinned"], -p["mtime"]))
    return out


# ---------------------------------------------------------------- Blender previews, read straight from the .blend

def _blend_blocks(f):
    """Yield (code, data_offset, length) for each block of an uncompressed .blend file (old and 5.x headers)."""
    head = f.read(17)
    if not head.startswith(b"BLENDER"):
        return
    if head[7:8] in (b"_", b"-"):  # classic: BLENDER + ptr size + endian + 3-digit version
        ptr = 8 if head[7:8] == b"-" else 4
        little = head[8:9] == b"v"
        f.seek(12)
        hdr = 16 + ptr
        while True:
            b = f.read(hdr)
            if len(b) < hdr:
                return
            code = b[:4]
            n = int.from_bytes(b[4:8], "little" if little else "big")
            yield code, f.tell(), n
            if code == b"ENDB":
                return
            f.seek(n, 1)
    else:  # BLENDER17-01v0500: 17-byte header, blocks of code, sdna, 8-byte address, 8-byte length, 8-byte count
        f.seek(17)
        while True:
            b = f.read(32)
            if len(b) < 32:
                return
            code = b[:4]
            n = int.from_bytes(b[16:24], "little")
            yield code, f.tell(), n
            if code == b"ENDB":
                return
            f.seek(n, 1)


def blend_thumbnail(path):
    """The preview Blender stores in the file (the TEST block), as PNG bytes; None if absent or compressed."""
    import struct
    import zlib

    try:
        with open(path, "rb") as f:
            for code, off, n in _blend_blocks(f):
                if code not in (b"REND", b"TEST"):
                    return None
                if code == b"TEST":
                    f.seek(off)
                    w, h = struct.unpack("<ii", f.read(8))
                    if not (0 < w <= 1024 and 0 < h <= 1024) or n < 8 + w * h * 4:
                        return None
                    px = f.read(w * h * 4)
                    rows = [b"\0" + px[(h - 1 - y) * w * 4:(h - y) * w * 4] for y in range(h)]  # stored bottom-up
                    raw = zlib.compress(b"".join(rows), 6)

                    def chunk(t, d):
                        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

                    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                            + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
    except (OSError, ValueError, struct.error):
        return None
    return None


def blend_has_thumb(path):
    try:
        with open(path, "rb") as f:
            for code, _, _ in _blend_blocks(f):
                if code == b"TEST":
                    return True
                if code != b"REND":  # the preview, when saved, comes right after the render info at the top
                    return False
    except OSError:
        pass
    return False
