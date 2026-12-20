"""Scene browser: finds the USD files under the configured folders on the rig, so the viewer can open any of them.

Pure Python (no Kit), so it is unit tested anywhere. Only files found by a scan can be opened: the client sends an
id from the list, never a path, so the control channel can't be used to read arbitrary files.
"""
import hashlib
import os
import threading
import time

USD_EXT = (".usd", ".usda", ".usdc", ".usdz")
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
    """Kit saves a preview next to a file it saved: <dir>/.thumbs/256x256/<file>.png."""
    d, f = os.path.split(path)
    for sub in ("256x256", "512x512", ""):
        p = os.path.join(d, ".thumbs", sub, f + ".png")
        if os.path.isfile(p):
            return p
    return None


class Browser:
    def __init__(self, roots, max_depth=5, max_files=4000, skip=()):
        # roots: [{"path": ..., "name": ...}] or plain paths
        self.roots = [r if isinstance(r, dict) else {"path": r} for r in roots]
        for r in self.roots:
            r["path"] = os.path.abspath(os.path.expandvars(os.path.expanduser(r["path"])))
            r.setdefault("name", os.path.basename(r["path"].rstrip("\\/")) or r["path"])
        self.max_depth, self.max_files = max_depth, max_files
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
            for d, dirs, files in os.walk(base):
                depth = os.path.relpath(d, base).count(os.sep) + (0 if d == base else 1)
                dirs[:] = sorted(x for x in dirs if x.lower() not in self.skip and not x.startswith("."))
                if depth >= self.max_depth:
                    dirs[:] = []
                for f in sorted(files):
                    if not f.lower().endswith(USD_EXT):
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
                    ))
                    if len(items) >= self.max_files:
                        break
                if len(items) >= self.max_files:
                    break
        items.sort(key=lambda x: (x["kind"] != "scene", -x["mtime"]))
        with self._lock:
            self.items = items
            self.by_id = {x["id"]: x for x in items}
            self.scanned_at = time.time()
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
