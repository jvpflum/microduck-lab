// Entry: served by the project hub, start on the project list; opened by mac/mdview (?host=...), go straight in.
import { bootViewer } from './viewer';
import { Home } from './home';

const q = new URLSearchParams(location.search);

async function hubStatus(): Promise<any | null> {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

async function start() {
  if (q.get('host')) {
    // mac/mdview: the control channel comes through an SSH tunnel, ?ctl=127.0.0.1:8212
    const host = q.get('host')!;
    const ctl = q.get('ctl') || `${host}:8212`;
    localStorage.setItem('mdview.host', host);
    bootViewer({ host, wsUrl: `ws://${ctl}`, httpBase: `http://${ctl}`, hub: false });
    return;
  }
  const st = await hubStatus();
  if (!st) {
    document.getElementById('loading-msg')!.textContent = 'No project hub here';
    document.getElementById('loading-sub')!.textContent = 'Open the hub address on the rig, or use mac/mdview.';
    return;
  }
  let viewing = false;
  const enter = () => {
    if (viewing) return;
    viewing = true;
    sessionStorage.setItem('mdview.inViewer', '1');
    home.hide();
    bootViewer({
      host: location.hostname,
      wsUrl: `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ctl`,
      httpBase: `${location.origin}/v`,
      hub: true,
      onHome: () => home.show(true),
    });
  };
  const home = new Home(enter);
  if (st.state === 'running' && sessionStorage.getItem('mdview.inViewer')) enter();
  else home.show(false, st);
}

start();
