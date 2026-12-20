"""A local copy of a scene that lives on a network share, with everything it refers to.

The renderer builds its texture cache only from local files: opened straight from a share, a scene comes out bright cyan.
Files keep their folder layout, so relative references still work. The share is only ever read.
"""
import os
import re
import shutil

KEEP_FREE = 10 << 30  # leave this much of the disk alone
MAX_CACHE = 15 << 30


def is_network(path):
    return path.replace("/", "\\").startswith("\\\\")


def local_path(path, cache):
    """\\\\server\\share\\a\\b.usd -> cache/server/share/a/b.usd"""
    parts = [re.sub(r'[<>:"|?*]', "_", p) for p in re.split(r"[\\\\/]+", path) if p not in ("", ".", "..")]
    return os.path.join(cache, *parts)


def same(a, b):
    try:
        x, y = os.stat(a), os.stat(b)
    except OSError:
        return False
    return x.st_size == y.st_size and abs(x.st_mtime - y.st_mtime) < 3


def folder_size(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def bring_near(path, cache, dependencies):
    """The path to open. dependencies(path) lists every file the scene uses. Falls back to the original path."""
    path = os.path.normpath(path)
    files = {path} | {os.path.normpath(f) for f in dependencies(path)}
    todo = [f for f in files if is_network(f) and os.path.isfile(f) and not same(f, local_path(f, cache))]
    need = sum(os.path.getsize(f) for f in todo)
    os.makedirs(cache, exist_ok=True)
    if todo and folder_size(cache) + need > MAX_CACHE:
        shutil.rmtree(cache, ignore_errors=True)  # only copies: start over
        todo = [f for f in files if is_network(f) and os.path.isfile(f)]
        need = sum(os.path.getsize(f) for f in todo)
        os.makedirs(cache, exist_ok=True)
    if need > MAX_CACHE or shutil.disk_usage(cache).free - need < KEEP_FREE:
        print("[viewer] too big to copy here, opening it over the network", flush=True)
        return path
    for f in todo:
        to = local_path(f, cache)
        os.makedirs(os.path.dirname(to), exist_ok=True)
        shutil.copy2(f, to + ".part")
        os.replace(to + ".part", to)
    print(f"[viewer] copied {len(todo)} of {len(files)} files, {need / 1e6:.0f} MB, from the network", flush=True)
    return local_path(path, cache)
