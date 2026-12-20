// Project list: what the hub found across the network. Nothing touches the GPU until a project is clicked.
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

type Project = { id: string; title: string; root: string; host: string; best: string; best_title: string; files: number; scenes: number; apps: string[]; mtime: number; thumb: string | null; pinned: boolean };
type File = { id: string; title: string; root: string; rel: string; host: string; app: string; kind: string; size: number; mtime: number; thumb: boolean };

function ago(t: number) {
  const s = Date.now() / 1000 - t;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 86400 * 60) return `${Math.round(s / 86400)} days ago`;
  return new Date(t * 1000).toLocaleDateString();
}
function tint(id: string) {
  const h = parseInt(id.slice(0, 6), 16) % 360;
  return `linear-gradient(135deg, hsl(${h} 45% 28%), hsl(${(h + 50) % 360} 50% 16%))`;
}
const APP = { omniverse: 'Omniverse', blender: 'Blender' } as Record<string, string>;

export class Home {
  private projects: Project[] = [];
  private files: File[] = [];
  private hosts: string[] = [];
  private host = '';
  private overViewer = false;
  private poll = 0;
  private busy = false;
  private status: any = null;

  constructor(private enter: () => void) {
    $<HTMLInputElement>('h-search').oninput = () => this.draw();
    $('h-rescan').onclick = () => this.load(true);
    $('h-close').onclick = () => this.hide();
    window.addEventListener('keydown', (e) => {
      if (!this.visible) return;
      if (e.key === 'Escape' && this.overViewer) this.hide();
      if (e.key === '/' && document.activeElement !== $('h-search')) { e.preventDefault(); $('h-search').focus(); }
    });
  }

  get visible() { return !$('home').hidden; }

  show(overViewer: boolean, st?: any) {
    this.overViewer = overViewer;
    document.exitPointerLock?.();
    $('home').hidden = false;
    $('h-close').hidden = !overViewer;
    if (!overViewer) $('loading').classList.add('gone');
    if (st) this.onStatus(st);
    this.load(false);
    clearInterval(this.poll);
    this.poll = window.setInterval(() => this.refreshStatus(), 2500);
    this.refreshStatus();
  }

  hide() {
    $('home').hidden = true;
    clearInterval(this.poll);
  }

  private async load(rescan: boolean) {
    const r = await fetch(`/api/projects${rescan ? '?rescan=1' : ''}`, { cache: 'no-store' });
    const d = await r.json();
    this.projects = d.projects; this.files = d.files;
    this.hosts = [...new Set((d.roots as any[]).map((x) => x.host || 'Studio Rig'))];
    this.draw();
    $('h-status').textContent = `${d.scanning ? 'Scanning… · ' : ''}${this.projects.length} projects, ${this.files.length} files in ${d.roots.length} folders` +
      ` · the GPU is only used while a project is open`;
    if (d.scanning || rescan) setTimeout(() => this.load(false), 2500);
  }

  private async refreshStatus() {
    try {
      const r = await fetch('/api/status', { cache: 'no-store' });
      this.onStatus(await r.json());
    } catch { /* hub restarting */ }
  }

  private onStatus(st: any) {
    this.status = st;
    const g = st.gpu || {};
    const others = (g.apps || []).filter((a: any) => !/python|kit/i.test(a.name) || st.state !== 'running');
    const busy = (g.util ?? 0) > 50;
    const who = others.filter((a: any) => a.gb === null || a.gb >= 0.5).map((a: any) => (a.gb === null ? a.name : `${a.name} ${a.gb} GB`)).join(', ');
    const chip = $('h-gpu');
    chip.className = 'gpu-chip' + (busy ? ' busy' : '');
    chip.textContent = g.total ? `GPU ${busy ? `${g.util}% busy` : 'free'} · ${(g.total - g.used).toFixed(0)} of ${g.total.toFixed(0)} GB free` : 'GPU status unknown';
    chip.title = who ? `In use by: ${who}` : '';
    const run = $('h-running');
    if (st.state === 'running' && !this.overViewer) {
      run.hidden = false;
      run.innerHTML = `<b>The viewer is open${st.title ? `: ${esc(st.title)}` : ''}.</b> <button id="h-return" class="pill">Return to it</button> <button id="h-stop" class="pill">Close it and free the GPU</button>`;
      $('h-return').onclick = () => this.enter();
      $('h-stop').onclick = async () => { run.innerHTML = 'Closing…'; await fetch('/api/stop', { method: 'POST' }); this.refreshStatus(); };
    } else run.hidden = true;
  }

  private async open(id: string, title: string) {
    if (this.busy) return;
    this.busy = true;
    const g = this.status?.gpu;
    const warn = g && g.util > 50 && this.status.state !== 'running'
      ? `The GPU is already ${g.util}% busy${(g.apps || []).length ? ` (${g.apps.map((a: any) => a.name).join(', ')})` : ''}, so this will share it.` : '';
    const L = $('loading');
    L.classList.remove('gone'); L.classList.add('indef');
    $('loading-msg').textContent = `Opening ${title}`;
    $('loading-sub').textContent = warn || 'Starting…';
    try {
      const r = await fetch('/api/open', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id, title }) });
      let st = await r.json();
      if (!r.ok) throw new Error(st.error || r.statusText);
      if (this.overViewer && st.state === 'running') { this.hide(); this.busy = false; return; } // the viewer shows its own loading
      const t0 = Date.now();
      while (st.state === 'starting') {
        $('loading-sub').textContent = `${st.step || 'Starting…'} ${Math.round((Date.now() - t0) / 1000)} s${warn ? ' · ' + warn : ''}`;
        await new Promise((res) => setTimeout(res, 700));
        st = await (await fetch('/api/status', { cache: 'no-store' })).json();
      }
      if (st.state === 'error') throw new Error(st.error);
      if (st.state === 'running') { this.busy = false; this.enter(); return; }
      throw new Error('the viewer did not start');
    } catch (e: any) {
      L.classList.remove('indef');
      $('loading-msg').textContent = `Couldn't open ${title}`;
      $('loading-sub').textContent = String(e?.message || e);
      setTimeout(() => L.classList.add('gone'), 6000);
      this.busy = false;
    }
  }

  private card(p: Project, big: boolean) {
    const b = document.createElement('button');
    b.className = 'b-card' + (big ? ' big' : '');
    b.title = `${p.host || 'Studio Rig'} · ${p.root} · opens ${p.best_title}`;
    const thumb = p.thumb
      ? `<img class="b-thumb" loading="lazy" alt="" src="/api/thumb/${encodeURIComponent(p.thumb)}">`
      : `<div class="b-thumb" style="background:${tint(p.id)}">${p.apps.map((a) => APP[a] || a).join(' + ')}</div>`;
    b.innerHTML = `${thumb}<div class="b-meta"><b>${esc(p.title)}</b>
      <span>${p.apps.map((a) => `<i class="tag ${a}">${APP[a] || a}</i>`).join('')}${esc(p.host || 'Studio Rig')}${p.title !== p.root ? ' · ' + esc(p.root) : ''}</span>
      <span>${p.scenes || p.files} ${p.scenes ? 'scene' : 'file'}${(p.scenes || p.files) === 1 ? '' : 's'} · ${ago(p.mtime)}</span></div>`;
    b.onclick = () => this.open(p.best, p.title);
    return b;
  }

  private fileCard(f: File) {
    const b = document.createElement('button');
    b.className = 'b-card';
    b.title = `${f.root} / ${f.rel}`;
    const thumb = f.thumb
      ? `<img class="b-thumb" loading="lazy" alt="" src="/api/thumb/${encodeURIComponent(f.id)}">`
      : `<div class="b-thumb" style="background:${tint(f.id)}">.${esc(f.rel.split('.').pop()!.toUpperCase())}</div>`;
    b.innerHTML = `${thumb}<div class="b-meta"><b>${esc(f.title)}</b><span><i class="tag ${f.app}">${APP[f.app]}</i>${esc(f.root)} / ${esc(f.rel)}</span><span>${ago(f.mtime)}</span></div>`;
    b.onclick = () => this.open(f.id, f.title);
    return b;
  }

  private draw() {
    const qs = $<HTMLInputElement>('h-search').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const nav = $('h-hosts');
    nav.replaceChildren(...(this.hosts.length > 1 ? ['', ...this.hosts] : []).map((h) => {
      const b = document.createElement('button');
      b.textContent = h || 'Everywhere';
      b.className = h === this.host ? 'on' : '';
      b.onclick = () => { this.host = h; this.draw(); };
      return b;
    }));
    const onHost = (h: string) => !this.host || (h || 'Studio Rig') === this.host;
    const match = (s: string) => qs.every((q) => s.toLowerCase().includes(q));
    const ps = this.projects.filter((p) => onHost(p.host) && match(`${p.title} ${p.root} ${p.best_title} ${p.apps.join(' ')}`));
    const out: HTMLElement[] = [];
    const section = (t: string) => { const d = document.createElement('div'); d.className = 'b-section'; d.textContent = t; return d; };
    if (!qs.length) {
      out.push(section('Top projects'));
      ps.slice(0, 6).forEach((p) => out.push(this.card(p, true)));
      if (ps.length > 6) { out.push(section('All projects')); ps.slice(6).forEach((p) => out.push(this.card(p, false))); }
    } else {
      if (ps.length) { out.push(section('Projects')); ps.forEach((p) => out.push(this.card(p, false))); }
      const fs = this.files.filter((f) => onHost(f.host) && match(`${f.title} ${f.root} ${f.rel}`)).slice(0, 60);
      if (fs.length) { out.push(section('Files')); fs.forEach((f) => out.push(this.fileCard(f))); }
    }
    if (out.length <= 1) {
      const d = document.createElement('div');
      d.className = 'b-empty';
      d.textContent = this.projects.length ? 'Nothing matches.' : 'Looking for projects…';
      out.push(d);
    }
    $('h-body').replaceChildren(...out);
  }
}
