"""Builds the copy for the home Apps VM: web/ plus Three.js and fonts, so it loads without outside sites.
python3 build-site.py <folder that holds node_modules/three> <output folder>"""
import re, shutil, sys, urllib.request
from pathlib import Path
mods, out = Path(sys.argv[1]) / 'node_modules/three', Path(sys.argv[2])
assert not out.exists(), f'{out} exists'
shutil.copytree('web', out)
def take(rel, name):
    t = out / 'three' / name
    if t.exists(): return
    t.parent.mkdir(parents=True, exist_ok=True); text = (mods / rel).read_text(); t.write_text(text)
    for q in re.findall(r"""from\s+['"](\.[^'"]+)['"]""", text):
        r = (Path(rel).parent / q); p = []
        for part in r.parts: p.pop() if part == '..' else p.append(part)
        r = '/'.join(p); take(r, r.removeprefix('examples/jsm/').removeprefix('build/') if r.startswith('build/') else 'addons/' + r.removeprefix('examples/jsm/'))
take('build/three.module.js', 'three.module.js')
for a in re.findall(r"three/addons/([^']+)'", (out / 'game.js').read_text()): take('examples/jsm/' + a, 'addons/' + a)
h = (out / 'index.html').read_text()
h, n = re.subn(r'https://cdn\.jsdelivr\.net/npm/three@0\.170\.0/build/', './three/', h); assert n == 1
h, n = re.subn(r'https://cdn\.jsdelivr\.net/npm/three@0\.170\.0/examples/jsm/', './three/addons/', h); assert n == 1
m = re.search(r'<link rel="stylesheet" href="(https://fonts[^"]+)">', h)
ua = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15'}
get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=ua), timeout=30).read()
css = get(m[1].replace('&amp;', '&')).decode()
css = '\n'.join(b for b in re.findall(r'(?:/\* latin \*/\s*)(@font-face \{.*?\})', css, re.S)); (out / 'fonts').mkdir()
for i, u in enumerate(sorted(set(re.findall(r'url\((https://[^)]+)\)', css)))):
    (out / f'fonts/{i}.woff2').write_bytes(get(u)); css = css.replace(u, f'./fonts/{i}.woff2')
assert '@font-face' in css
h = h.replace(m[0], '<style>' + css + '</style>\n<link rel="apple-touch-icon" href="icon.png">\n<meta name="apple-mobile-web-app-capable" content="yes">')
assert not re.search(r'(?:src|href)="https?://|url\(https', h)
(out / 'index.html').write_text(h); Path('web-icon.png').exists() and shutil.copy('web-icon.png', out / 'icon.png')
print(sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) // 1000, 'kB', len(list(out.rglob('*.js'))), 'scripts')
