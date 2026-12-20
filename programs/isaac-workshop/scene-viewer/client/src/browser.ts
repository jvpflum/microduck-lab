// Scene browser: every USD file the rig found under its scene folders, searchable, opened with one click.
import type { Control, Msg } from './ctl';

type Item = { id: string; root: string; rel: string; name: string; title: string; ext: string; size: number; mtime: number; kind: string; thumb: boolean };

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const RECENT = 'mdview.recent';

function ago(t: number) {
  const s = Date.now() / 1000 - t;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 86400 * 60) return `${Math.round(s / 86400)} days ago`;
  return new Date(t * 1000).toLocaleDateString();
}
const mb = (n: number) => (n > 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)} GB` : n > 2 ** 20 ? `${(n / 2 ** 20).toFixed(0)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`);
// a stable colour per file, so cards without a preview are still easy to tell apart
function tint(id: string) {
  const h = parseInt(id.slice(0, 6), 16) % 360;
  return `linear-gradient(135deg, hsl(${h} 45% 28%), hsl(${(h + 50) % 360} 50% 16%))`;
}

export class SceneBrowser {
  private items: Item[] = [];
  private roots: string[] = [];
  private root = '';
  private scanning = false;
  current = '';

  constructor(private ctl: Control, private ctlBase: string, private onOpen: (name: string) => void) {
    ctl.on('browse', (m: Msg) => {
      this.items = m.items; this.roots = m.roots; this.scanning = m.scanning;
      if (!this.isOpen) return;
      this.draw();
    });
    $('btn-browse').onclick = () => this.toggle();
    $('b-close').onclick = () => this.close();
    $('b-rescan').onclick = () => { this.scanning = true; this.draw(); ctl.send({ t: 'browse', rescan: true }); };
    $('browser').addEventListener('mousedown', (e) => e.target === $('browser') && this.close());
    $<HTMLInputElement>('b-search').oninput = () => this.draw();
    $<HTMLInputElement>('b-assets').onchange = () => this.draw();
    $('b-search').addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { const first = $('b-list').querySelector('.b-card') as HTMLElement | null; first?.click(); }
      if (e.key === 'Escape') { e.stopPropagation(); this.close(); }
    });
  }

  get isOpen() { return !$('browser').hidden; }

  toggle() { this.isOpen ? this.close() : this.open(); }

  open() {
    document.exitPointerLock?.();
    $('browser').hidden = false;
    this.ctl.send({ t: 'browse' });
    this.draw();
    const s = $<HTMLInputElement>('b-search');
    s.value = '';
    setTimeout(() => s.focus(), 30);
  }

  close() {
    (document.activeElement as HTMLElement | null)?.blur(); // a hidden search box would keep swallowing the flying keys
    $('browser').hidden = true;
  }

  private pick(it: Item) {
    const recent = [it.id, ...this.recent().filter((x) => x !== it.id)].slice(0, 6);
    localStorage.setItem(RECENT, JSON.stringify(recent));
    this.ctl.send({ t: 'open', id: it.id });
    this.onOpen(it.title);
    this.close();
  }

  private recent(): string[] {
    try { return JSON.parse(localStorage.getItem(RECENT) || '[]'); } catch { return []; }
  }

  private card(it: Item) {
    const b = document.createElement('button');
    b.className = 'b-card' + (this.current === 'file-' + it.id ? ' current' : '');
    b.title = `${it.root} / ${it.rel}`;
    const thumb = it.thumb
      ? `<img class="b-thumb" loading="lazy" alt="" src="http://${this.ctlBase}/thumb/${encodeURIComponent(it.id)}">`
      : `<div class="b-thumb" style="background:${tint(it.id)}">.${esc(it.ext.toUpperCase())}</div>`;
    const folder = it.rel.includes('/') ? it.rel.slice(0, it.rel.lastIndexOf('/')) : '';
    b.innerHTML = `${thumb}<div class="b-meta"><b>${esc(it.title)}</b>
      <span>${it.kind === 'asset' ? '<i class="tag">part</i>' : ''}${esc(it.root)}${folder ? ' / ' + esc(folder) : ''}</span>
      <span>${mb(it.size)} · ${ago(it.mtime)}</span></div>`;
    b.onclick = () => this.pick(it);
    return b;
  }

  private draw() {
    const qs = $<HTMLInputElement>('b-search').value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const assets = $<HTMLInputElement>('b-assets').checked;
    const nav = $('b-roots');
    nav.replaceChildren(...['', ...this.roots].map((r) => {
      const b = document.createElement('button');
      b.textContent = r || 'All folders';
      b.className = r === this.root ? 'on' : '';
      b.onclick = () => { this.root = r; this.draw(); };
      return b;
    }));
    const hit = (it: Item) =>
      (assets || it.kind === 'scene' || qs.length > 0) &&
      (!this.root || it.root === this.root) &&
      qs.every((q) => `${it.name} ${it.root} ${it.rel}`.toLowerCase().includes(q));
    const shown = this.items.filter(hit);
    const recentIds = this.recent();
    const recent = qs.length ? [] : recentIds.map((id) => this.items.find((x) => x.id === id)).filter((x): x is Item => !!x && (!this.root || x.root === this.root));
    const list = $('b-list');
    const out: HTMLElement[] = [];
    const section = (t: string) => { const d = document.createElement('div'); d.className = 'b-section'; d.textContent = t; return d; };
    if (recent.length) { out.push(section('Recent')); recent.forEach((x) => out.push(this.card(x))); out.push(section('All')); }
    shown.slice(0, 400).forEach((x) => out.push(this.card(x)));
    if (!shown.length) {
      const d = document.createElement('div');
      d.className = 'b-empty';
      d.textContent = this.scanning ? 'Looking through the rig’s folders…' : this.items.length ? 'Nothing matches.' : 'No USD files found in the rig’s scene folders.';
      out.push(d);
    }
    list.replaceChildren(...out);
    const nScenes = this.items.filter((x) => x.kind === 'scene').length;
    $('b-status').textContent = `${this.scanning ? 'Scanning… · ' : ''}${nScenes} scenes and ${this.items.length - nScenes} parts in ${this.roots.length} folders on the rig` +
      (shown.length > 400 ? ` · showing 400 of ${shown.length}, search to narrow` : '') + ' · Enter opens the first match';
  }
}
