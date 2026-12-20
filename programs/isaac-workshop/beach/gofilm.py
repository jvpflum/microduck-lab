"""Runs the whole film and gets it to the end.  python gofilm.py out=out\\film4k w=3840 h=2160 spp=128 [n=5]

Makes the water frames a little ahead of the renderer, and starts the renderer again after a crash or after a game has finished."""
import sys, os, subprocess, time, shutil
a = dict(q.split('=', 1) for q in sys.argv[1:]); R = os.environ['BEACH_ROOT']; FD = os.path.join(R, 'film') + os.sep; N = int(a.get('to', 215)); out = a['out']; os.makedirs(out, exist_ok=True); AHEAD = int(a.get('ahead', 60)); W = int(a.get('n', 4)); go = os.path.join(R, 'go.bat')
done = lambda k: os.path.exists(os.path.join(out, 'f_%04d.png' % k)); wat = lambda k: os.path.exists(FD + 'wat_%04d.usdc' % k); ren = None; mk = {}; t0 = time.time(); fails = {}; rest = 0; crashes = 0; said = -1
sys.path.insert(0, R); BUSY = ('UltimaOffline', 'UnrealEditor', 'iRacing')
def busy(): t = subprocess.run(['tasklist', '/FO', 'CSV', '/NH'], capture_output=True, text=True, errors='replace').stdout; return any('"' + b in t for b in BUSY)
while True:
    left = [k for k in range(N) if not done(k)]
    if not left and ren is None: break
    if left:
        for g in list(mk):   # a group of neighbouring water frames is one process, so its start is paid once
            if mk[g].poll() is not None:
                if mk[g].returncode or not all(wat(k) or done(k) for k in g): fails[g] = fails.get(g, 0) + 1; print('[g] water', g, 'failed', fails[g], flush=True)
                del mk[g]
        if max(fails.values(), default=0) > 2: print('[g] Error: water keeps failing', flush=True); break
        near = [k for k in left if k < left[0] + AHEAD and not wat(k) and not any(k in g for g in mk)]
        while near and len(mk) < W and shutil.disk_usage(R).free > 40e9 and not busy(): g = tuple(near[:6]); near = near[6:]; mk[g] = subprocess.Popen(['cmd', '/c', go, 'film.py', 'water', 'n=1', 'f=' + ','.join(map(str, g))], stdout=open(FD + 'log_%04d.txt' % g[0], 'w'), stderr=subprocess.STDOUT)
    if ren is not None and ren.poll() is not None:
        rc = ren.returncode; ren = None; rest = time.time() + (60 if rc == 3 else 5)
        if rc not in (0, 3): crashes += 1; print('[g] renderer stopped with', rc, flush=True)
        if crashes > 8: print('[g] Error: the renderer keeps stopping', flush=True); break
    if ren is None and left and wat(left[0]) and time.time() > rest and not busy(): ren = subprocess.Popen(['cmd', '/c', go, 'filmrender.py', 'roll=%s' % a['roll'] if 'roll' in a else 'keep=1', 'wait=1', 'to=%d' % N] + ['%s=%s' % q for q in a.items() if q[0] in ('out', 'w', 'h', 'spp', 'blend', 'iso')], stdout=open(FD + 'render_%d.txt' % int(time.time()), 'w'), stderr=subprocess.STDOUT)
    n = N - len(left)
    if n // 10 != said: said = n // 10; print('[g] %d of %d after %.0f min' % (n, N, (time.time() - t0) / 60), flush=True)
    time.sleep(2)
print('[g] END %d of %d pictures, %.0f min' % (sum(map(done, range(N))), N, (time.time() - t0) / 60), flush=True)
