"""Finishes the film.  python cut.py in=out\\film4k out=beach-wave.mp4 [shutter=.5] [crf=14]

Motion blur is added here, from the movement between neighbouring frames (optical flow), because the water has a new mesh in every frame
and the renderer cannot know where each part of it came from. The sound is made from filtered noise: no recordings are used."""
import sys, os, subprocess
import numpy as np, cv2
from multiprocessing import Pool
from scipy.signal import butter, sosfilt
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
a = dict(q.split('=', 1) for q in sys.argv[1:]); D = a['in']; SH = float(a.get('shutter', .5)); FPS = 25; fs = sorted(f for f in os.listdir(D) if f.startswith('f_') and f.endswith('.png')); N = len(fs)
def rd(i): return cv2.imread(os.path.join(D, fs[min(max(i, 0), N - 1)]))
def flow(p, q, w=960):   # on a small copy; the blur is only a few pixels long
    s = w / p.shape[1]; g = [cv2.cvtColor(cv2.resize(i, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for i in (p, q)]; d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); f = d.calc(g[0], g[1], None); back = d.calc(g[1], g[0], None); h, w_ = g[0].shape; X, Y = np.meshgrid(np.arange(w_, dtype=np.float32), np.arange(h, dtype=np.float32)); e = np.linalg.norm(f + cv2.remap(back, X + f[..., 0], Y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), axis=2); f = f * np.exp(-(e / 1.5) ** 2)[..., None]   # where both directions disagree, do not blur
    return cv2.resize(cv2.GaussianBlur(f, (0, 0), 2.), (p.shape[1], p.shape[0])) / s
def frame(i):
    cv2.setNumThreads(1); p = rd(i); v = [flow(p, rd(j)) for j in (i - 1, i + 1) if 0 <= j < N]; f = v[0] if len(v) == 1 else (v[1] - v[0]) / 2
    if N < 2 or SH <= 0: return p.tobytes()
    f = (f * np.minimum(1, 60 * p.shape[1] / 3840 / (np.linalg.norm(f, axis=2, keepdims=True) + 1e-6))).astype(np.float32); h, w = p.shape[:2]; X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)); L = (p.astype(np.float32) / 255) ** 2.2; n = 9; o = sum(cv2.remap(L, (X + f[..., 0] * t).astype(np.float32), (Y + f[..., 1] * t).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for t in np.linspace(-SH / 2, SH / 2, n).astype(np.float32)) / n
    return np.clip(o ** (1 / 2.2) * 255 + .5, 0, 255).astype(np.uint8).tobytes()
def sound(path, dur, sr=48000):   # far surf, this wave (it rises, breaks at 'brk', then runs up the sand), bubbles in the foam, a breeze
    n = int((dur + .5) * sr); g = np.random.default_rng(12); t = np.arange(n) / sr; bp = lambda x, lo, hi: sosfilt(butter(2, (lo, hi), 'band', fs=sr, output='sos'), x); brk = float(a.get('brk', 2.0)); k = lambda p, v: np.interp(t, p, v); out = []
    chirp = np.zeros(n)
    for j in range(int(dur * 260)): s = int(g.uniform(min(brk + 1.5, dur * .5), dur) * sr); f0 = g.uniform(900, 5200); m = int(sr * g.uniform(.004, .02)); e = min(m, n - s); q = np.arange(e) / sr; chirp[s:s + e] += np.sin(2 * np.pi * f0 * q * (1 + 6 * q)) * np.exp(-q * 5 / (m / sr)) * g.uniform(.1, 1) ** 2
    for c in range(2):
        w = g.normal(size=n); w2 = g.normal(size=n); slow = gaussian_filter1d(g.normal(size=n // 480 + 2), 60); slow = np.interp(t, np.arange(len(slow)) * .01, slow / slow.std()); far = bp(w, 60, 480) * (1 + .25 * slow) * .55; rise = k((0, brk, brk + .8, brk + 2.5, dur), (.10, .55, 1., .55, .22)); body = bp(w2, 45, 260) * rise * 1.9; roar = bp(w, 250, 2200) * k((0, max(brk - .6, .01), brk + .7, brk + 2.2, brk + 5, dur), (.03, .12, 1., .62, .28, .12)) * .9; hiss = bp(w2, 2200, 9500) * k((0, brk, brk + 1.2, brk + 3.5, dur - 1, dur), (.02, .06, .55, .62, .34, .22)) * .42; out.append(far + body + roar + hiss + np.roll(chirp, c * 40) * .035 + bp(w, 120, 700) * .10 * (1 + .5 * slow))
    x = np.stack(out, 1); x = .8 * x + .2 * x[:, ::-1]; x *= (np.clip(t / .7, 0, 1) * np.clip((dur - t) / 1.2, 0, 1))[:, None]; x = np.tanh(x / np.abs(x).max() * 1.15) * .8
    wavfile.write(path, sr, (x * 32767).astype(np.int16))
if __name__ == '__main__':
    dur = N / FPS; O = a['out']; sound(O + '.wav', dur); h, w = rd(0).shape[:2]; print('frames', N, w, h, flush=True)
    vf = 'fade=t=in:st=0:d=0.5,fade=t=out:st=%.2f:d=0.6,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' % max(dur - .6, 0); ff = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (w, h), '-r', str(FPS), '-i', '-', '-i', O + '.wav', '-vf', vf, '-af', 'loudnorm=I=-18:TP=-1.5:LRA=9,aresample=48000', '-t', str(dur), '-c:v', 'libx264', '-crf', a.get('crf', '14'), '-preset', 'slow', '-threads', '12', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', O], stdin=subprocess.PIPE)
    with Pool(int(a.get('n', 6))) as P:
        for k, b in enumerate(P.imap(frame, range(N))):
            ff.stdin.write(b)
            if k % 50 == 0: print('frame', k, flush=True)
    ff.stdin.close(); print('CUT OK' if ff.wait() == 0 else 'Error: ffmpeg failed', flush=True)
