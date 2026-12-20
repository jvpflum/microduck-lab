// Scene Viewer client: video from the rig, camera intents back to it, and the glass UI around both.
import { Control, Msg } from './ctl';
import { VideoStream, netStats } from './stream';
import { SceneBrowser } from './browser';

export type ViewerOpts = {
  host: string; // the rig, for the WebRTC video
  wsUrl: string; // control channel
  httpBase: string; // stills and previews
  hub: boolean; // served by the project hub: Done goes back to the project list
  onHome?: () => void;
};

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

export function bootViewer(opts: ViewerOpts) {
const HOST = opts.host;
document.body.classList.add('viewing');
if (opts.hub) document.body.classList.add('hub');

const pref = {
  res: localStorage.getItem('mdview.res') || '1440',
  sens: Number(localStorage.getItem('mdview.sens') || 1),
  invert: localStorage.getItem('mdview.invert') === '1',
};

const ctl = new Control(opts.wsUrl);
let scenes: { id: string; name: string; blurb: string }[] = [];
let current = '';
let bookmarks: any[] = [];
let render: any = {};
let cam: any = {};
let activeShot = -1;
let tour: number | null = null;

// ---------------------------------------------------------------- loading + toasts
const loading = $('loading');
function showLoading(msg: string, p: number | null, sub = '') {
  loading.classList.remove('gone');
  loading.classList.toggle('indef', p === null);
  $('loading-msg').textContent = msg;
  $('loading-sub').textContent = sub;
  if (p !== null) $('ring-p').style.strokeDashoffset = String(276.5 * (1 - Math.max(0.02, Math.min(1, p))));
}
const hideLoading = () => loading.classList.add('gone');
function toast(html: string, bad = false, ms = 3200) {
  const el = document.createElement('div');
  el.className = 'toast' + (bad ? ' bad' : '');
  el.innerHTML = html;
  $('toasts').appendChild(el);
  setTimeout(() => el.remove(), ms);
}
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

// ---------------------------------------------------------------- video
let streamUp = false, rigUp = false;
const video = new VideoStream(HOST, {
  onReady: () => {
    streamUp = true;
    document.body.classList.add('live');
    if (rigUp && current) hideLoading();
  },
  onLost: (why) => {
    if (stopped) return;
    streamUp = false;
    document.body.classList.remove('live');
    showLoading('Video stream lost', null, why + ' · retrying');
    video.restartPage();
  },
}, () => !rigUp || !loading.classList.contains('gone'));
showLoading('Connecting to the render rig…', null, HOST);
// connect on the rig's first hello: by then it has freed the seat of any page that just closed
let asked = false;
let resizeT = 0;
window.addEventListener('resize', () => {
  clearTimeout(resizeT);
  resizeT = window.setTimeout(() => asked && pref.res === 'native' && video.reconnect(pref.res), 900);
});

// ---------------------------------------------------------------- rig messages
ctl.on('_open', () => { rigUp = true; });
ctl.on('_close', () => { rigUp = false; if (!stopped) showLoading('Lost the rig', null, 'reconnecting…'); });
const browser = new SceneBrowser(ctl, opts.httpBase, (name) => showLoading(`Opening ${name}`, null, 'on the rig'));
ctl.on('toast', (m: Msg) => toast(esc(String(m.msg)), !!m.bad, 6000));
let stopped = false;
ctl.on('stopped', () => {
  stopped = true;
  sessionStorage.removeItem('mdview.inViewer');
  if (opts.hub) { showLoading('Closing the viewer…', null, 'freeing the GPU'); setTimeout(() => location.reload(), 1500); return; }
  showLoading('Viewer closed on the rig', 0, 'Its GPU memory is free again. Run mdview to open it next time.');
  $('loading').classList.remove('indef');
});
$('btn-done').onclick = () => ctl.send({ t: 'quit' });
ctl.on('hello', (m: Msg) => {
  if (!asked) { asked = true; video.connect(pref.res); }
  scenes = m.scenes; current = m.scene || ''; bookmarks = m.bookmarks || []; render = m.render; cam = m.cam;
  browser.current = current;
  drawScenes(); drawRail(); syncPanel(); drawTimeline(m.timeline);
  if (current && streamUp) hideLoading();
  else if (current) showLoading('Starting the video stream…', null, HOST);
});
ctl.on('loading', (m: Msg) => {
  const nm = scenes.find((s) => s.id === m.scene)?.name;
  showLoading(nm ? `Loading ${nm}` : 'Loading…', m.p > 0 ? m.p : null, m.msg || '');
});
ctl.on('render', (m: Msg) => { render = m.render; syncPanel(); });
ctl.on('cam', (m: Msg) => { cam = m.cam; syncPanel(); });
ctl.on('shot', (m: Msg) => {
  const url = `${opts.httpBase}${m.url}`;
  toast(`Still saved · <a href="${esc(url)}" target="_blank" rel="noopener">${esc(m.name)}</a>`, false, 6000);
});
ctl.on('stats', (m: Msg) => {
  $('m-render').textContent = m.fps.toFixed(0);
  cam = m.cam;
  const hero = m.rendermode === 'path traced';
  const b = $('m-mode');
  b.textContent = hero ? (m.refined < 1 ? `path traced · ${Math.round(m.refined * 100)}%` : 'path traced') : 'real-time';
  b.title = `slowest recent frame ${m.worst} ms`;
  b.classList.toggle('hero', hero);
  if (m.gpu) $('m-gpu').textContent = `${m.gpu.used}`;
  syncSpeed();
});
setInterval(async () => {
  $('m-stream').textContent = video.fps ? video.fps.toFixed(0) : '–';
  $('m-rtt').textContent = isNaN(ctl.rtt) ? '–' : ctl.rtt.toFixed(0);
  const n = await netStats();
  if (n) {
    $('m-net').textContent = n.mbps.toFixed(0);
    $('m-net-wrap').title = `${n.codec} · jitter buffer ${n.jitterMs.toFixed(0)} ms · decode ${n.decodeMs.toFixed(1)} ms · lost ${n.lost}`;
  }
}, 500);

// ---------------------------------------------------------------- scenes + shots
function drawScenes() {
  const nav = $('scenes');
  nav.replaceChildren(...scenes.filter((s) => !opts.hub || s.id === current).map((s) => {
    const b = document.createElement('button');
    b.className = (s.id === current ? 'on ' : '') + ((s as any).browsed ? 'browsed' : '');
    b.innerHTML = `${esc(s.name)}<small>${esc(s.blurb || '')}</small>`;
    b.onclick = () => s.id !== current && ctl.send({ t: 'scene', id: s.id });
    return b;
  }));
}
function drawRail() {
  const rail = $('rail');
  rail.replaceChildren(...bookmarks.map((bm, i) => {
    const b = document.createElement('button');
    b.className = (i === activeShot ? 'on ' : '') + (bm.user ? 'user' : '');
    b.innerHTML = `${i < 9 ? `<kbd>${i + 1}</kbd>` : ''}${esc(String(bm.name).replace(/-/g, ' '))}`;
    b.onclick = () => goto(i);
    return b;
  }));
}
function goto(i: number, secs = 1.8) {
  if (!bookmarks.length) return;
  activeShot = ((i % bookmarks.length) + bookmarks.length) % bookmarks.length;
  ctl.send({ t: 'goto', i: activeShot, secs });
  drawRail();
  ($('rail').children[activeShot] as HTMLElement | undefined)?.scrollIntoView({ inline: 'center', behavior: 'smooth' });
}
function toggleTour() {
  if (tour !== null) { clearInterval(tour); tour = null; $('btn-tour').classList.remove('on'); $('btn-tour').textContent = '▶ Tour'; return; }
  goto(activeShot + 1, 3.2);
  tour = window.setInterval(() => goto(activeShot + 1, 3.2), 7000);
  $('btn-tour').classList.add('on'); $('btn-tour').textContent = '❚❚ Tour';
}
const stopTour = () => tour !== null && toggleTour();
$('btn-tour').onclick = toggleTour;
$('btn-save').onclick = () => { ctl.send({ t: 'bookmark' }); toast('View saved to the shot rail'); };
$('btn-shot').onclick = () => ctl.send({ t: 'shot' });

let tlInfo: any = null, playing = false;
function drawTimeline(tl: any) {
  tlInfo = tl;
  $('timeline').hidden = !tl;
  if (tl) { const r = $<HTMLInputElement>('rng-time'); r.min = String(tl.start / tl.fps); r.max = String(tl.end / tl.fps); r.step = String(1 / tl.fps); }
}
$('btn-play').onclick = () => { playing = !playing; $('btn-play').textContent = playing ? '❚❚' : '▶'; ctl.send({ t: 'timeline', play: playing }); };
$<HTMLInputElement>('rng-time').oninput = (e) => tlInfo && ctl.send({ t: 'timeline', time: Number((e.target as HTMLInputElement).value) });

// ---------------------------------------------------------------- settings panel
function seg(id: string, get: () => string, set: (v: string) => void) {
  const el = $(id);
  el.querySelectorAll('button').forEach((b) => (b.onclick = () => { set(b.dataset.v!); sync(); }));
  const sync = () => el.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === get()));
  return sync;
}
function slider(id: string, out: string, fmt: (v: number) => string, get: () => number, set: (v: number) => void) {
  const r = $<HTMLInputElement>(id);
  r.oninput = () => { set(Number(r.value)); $(out).textContent = fmt(Number(r.value)); };
  return () => { if (document.activeElement !== r) { r.value = String(get()); $(out).textContent = fmt(get()); } };
}
const check = (id: string, get: () => boolean, set: (v: boolean) => void) => {
  const c = $<HTMLInputElement>(id);
  c.onchange = () => set(c.checked);
  return () => (c.checked = get());
};
const R = (patch: any) => { Object.assign(render, patch); ctl.send({ t: 'render', ...patch }); };
const syncers = [
  seg('seg-mode', () => render.mode, (v) => R({ mode: v })),
  seg('seg-dlss', () => String(render.dlss), (v) => R({ dlss: Number(v) })),
  seg('seg-cam', () => cam.mode, (v) => { cam.mode = v; ctl.send({ t: 'cam', mode: v }); $('capture').classList.toggle('orbit', v === 'orbit'); }),
  seg('seg-res', () => pref.res, (v) => { pref.res = v; localStorage.setItem('mdview.res', v); video.reconnect(v); }),
  check('chk-fg', () => !!render.fg, (v) => R({ fg: v })),
  check('chk-bloom', () => !!render.bloom, (v) => R({ bloom: v })),
  check('chk-dof', () => !!render.dof, (v) => R({ dof: v })),
  check('chk-invert', () => pref.invert, (v) => { pref.invert = v; localStorage.setItem('mdview.invert', v ? '1' : '0'); }),
  slider('rng-focal', 'out-focal', (v) => `${v.toFixed(0)} mm`, () => cam.focal ?? 35, (v) => ctl.send({ t: 'cam', focal: v })),
  slider('rng-fstop', 'out-fstop', (v) => `f/${v.toFixed(1)}`, () => cam.fstop || 8, (v) => { cam.fstop = v; ctl.send({ t: 'cam', fstop: v }); }),
  slider('rng-focus', 'out-focus', (v) => `${v.toFixed(2)} m`, () => cam.focus || 1, (v) => { cam.focus = v; ctl.send({ t: 'cam', focus: v }); }),
  slider('rng-ev', 'out-ev', (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}`, () => render.ev ?? 0, (v) => R({ ev: v })),
  slider('rng-sens', 'out-sens', (v) => `${v.toFixed(2)}×`, () => pref.sens, (v) => { pref.sens = v; localStorage.setItem('mdview.sens', String(v)); }),
];
const syncSpeed = slider('rng-speed', 'out-speed', (v) => `${Math.pow(2, v).toFixed(2)} m/s`, () => Math.log2(cam.speed || 1), (v) => ctl.send({ t: 'cam', speed: Math.pow(2, v) }));
$<HTMLSelectElement>('sel-spp').onchange = (e) => R({ hero_spp: Number((e.target as HTMLSelectElement).value) });
function syncPanel() {
  syncers.forEach((s) => s());
  syncSpeed();
  $<HTMLSelectElement>('sel-spp').value = String(render.hero_spp ?? 512);
  $('capture').classList.toggle('orbit', cam.mode === 'orbit');
  drawScenes();
}
const togglePanel = () => ($('panel').hidden = !$('panel').hidden);
$('btn-panel').onclick = togglePanel;

// ---------------------------------------------------------------- input: keyboard, mouse, gamepad -> intents
const cap = $('capture');
const keys = new Set<string>();
let lookX = 0, lookY = 0, wheel = 0, dragging = false;
const locked = () => document.pointerLockElement === cap;

cap.addEventListener('mousedown', (e) => {
  cap.focus();
  stopTour();
  if (cam.mode === 'orbit' || e.button !== 0) { dragging = true; return; }
  if (!locked()) cap.requestPointerLock?.();
});
window.addEventListener('mouseup', () => (dragging = false));
document.addEventListener('pointerlockchange', () => document.body.classList.toggle('locked', locked()));
window.addEventListener('mousemove', (e) => {
  if (locked() || dragging) {
    const k = pref.sens * (dragging && cam.mode === 'orbit' ? 1.6 : 1);
    lookX += e.movementX * k;
    lookY += e.movementY * k * (pref.invert ? -1 : 1);
  }
});
cap.addEventListener('wheel', (e) => { e.preventDefault(); wheel += Math.sign(e.deltaY) * Math.min(3, Math.abs(e.deltaY) / 60 + 0.4); }, { passive: false });
cap.addEventListener('contextmenu', (e) => e.preventDefault());

const MOVE = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'ShiftLeft', 'ShiftRight']);
window.addEventListener('keydown', (e) => {
  if (!$('home').hidden) return;
  if (browser.isOpen) { if (e.key === 'Escape') browser.close(); return; }
  if ((e.target as HTMLElement).closest?.('input, select')) return;
  if (e.key === '/' || (e.code === 'KeyK' && (e.metaKey || e.ctrlKey))) { e.preventDefault(); browser.open(); return; }
  if (MOVE.has(e.code)) { keys.add(e.code); e.preventDefault(); stopTour(); return; }
  if (e.repeat) return;
  const n = Number(e.key);
  if (n >= 1 && n <= 9) goto(n - 1);
  else if (e.code === 'KeyO') { const m = cam.mode === 'orbit' ? 'fly' : 'orbit'; cam.mode = m; ctl.send({ t: 'cam', mode: m }); document.exitPointerLock?.(); syncPanel(); toast(m === 'orbit' ? 'Orbit: drag to circle, scroll to dolly' : 'Fly: click to look around'); }
  else if (e.code === 'KeyH') document.body.classList.toggle('hide-ui');
  else if (e.code === 'KeyF') (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()).catch(() => {});
  else if (e.code === 'KeyR') togglePanel();
  else if (e.code === 'KeyT') toggleTour();
  else if (e.code === 'KeyP') ctl.send({ t: 'shot' });
  else if (e.code === 'KeyB') $('btn-save').click();
  else if (e.code === 'BracketRight') goto(activeShot + 1);
  else if (e.code === 'BracketLeft') goto(activeShot - 1);
  else if (e.code === 'KeyL') R({ mode: render.mode === 'live' ? 'auto' : render.mode === 'auto' ? 'pt' : 'live' }), syncPanel();
});
window.addEventListener('keyup', (e) => keys.delete(e.code));
window.addEventListener('blur', () => keys.clear());

let hintGone = false;
const k = (c: string) => (keys.has(c) ? 1 : 0);
let lastSent = 0, wasMoving = false, padBtn: boolean[] = [];
function frame(t: number) {
  requestAnimationFrame(frame);
  // gamepad: left stick move, right stick look, triggers up/down, A next shot, B previous, bumpers speed
  let gx = 0, gy = 0, gz = 0, glx = 0, gly = 0, gboost = false;
  const pad = navigator.getGamepads?.().find((p) => p && p.connected);
  if (pad) {
    const dz = (v: number) => (Math.abs(v) < 0.12 ? 0 : Math.sign(v) * ((Math.abs(v) - 0.12) / 0.88) ** 1.6);
    gy = -dz(pad.axes[1]); gx = dz(pad.axes[0]);
    glx = dz(pad.axes[2] ?? 0) * 14; gly = dz(pad.axes[3] ?? 0) * 14 * (pref.invert ? -1 : 1);
    gz = (pad.buttons[7]?.value ?? 0) - (pad.buttons[6]?.value ?? 0);
    gboost = !!pad.buttons[10]?.pressed;
    const press = (i: number) => pad.buttons[i]?.pressed && !padBtn[i];
    if (press(0)) goto(activeShot + 1);
    if (press(1)) goto(activeShot - 1);
    if (press(5)) wheel -= 1;
    if (press(4)) wheel += 1;
    if (press(3)) { const m = cam.mode === 'orbit' ? 'fly' : 'orbit'; cam.mode = m; ctl.send({ t: 'cam', mode: m }); }
    padBtn = pad.buttons.map((b) => b.pressed);
    if (gx || gy || gz || glx || gly) stopTour();
  }
  const mv = [
    k('KeyW') + k('ArrowUp') - k('KeyS') - k('ArrowDown') + gy,
    k('KeyD') + k('ArrowRight') - k('KeyA') - k('ArrowLeft') + gx,
    k('KeyE') + k('Space') - k('KeyQ') + gz,
  ].map((v) => Math.max(-1, Math.min(1, v)));
  const moving = mv.some((v) => v !== 0);
  lookX += glx; lookY += gly;
  const hasLook = lookX !== 0 || lookY !== 0 || wheel !== 0;
  // ~60 Hz while there is anything to say, plus one final zero so the rig stops cleanly
  if ((moving || hasLook || wasMoving) && t - lastSent >= 15 && ctl.backlog < 4096) {
    ctl.send({ t: 'in', mv, look: [lookX, lookY], zoom: wheel, boost: keys.has('ShiftLeft') || keys.has('ShiftRight') || gboost });
    lookX = lookY = wheel = 0;
    lastSent = t;
    wasMoving = moving;
    if (!hintGone && (moving || hasLook)) { hintGone = true; setTimeout(() => $('hint').classList.add('gone'), 2500); }
  }
}
requestAnimationFrame(frame);

$('btn-home').onclick = () => opts.onHome?.();
}
