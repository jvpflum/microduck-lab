// Control channel to the rig: a plain WebSocket with automatic reconnect and round-trip timing.
export type Msg = { t: string; [k: string]: any };

export class Control {
  private ws: WebSocket | null = null;
  private handlers = new Map<string, ((m: Msg) => void)[]>();
  private retry = 400;
  rtt = NaN;
  open = false;

  constructor(private url: string) {
    this.connect();
    setInterval(() => this.send({ t: 'ping', c: performance.now() }), 1000);
    this.on('pong', (m) => {
      const r = performance.now() - m.c;
      this.rtt = isNaN(this.rtt) ? r : this.rtt * 0.7 + r * 0.3;
    });
  }

  on(t: string, fn: (m: Msg) => void) {
    if (!this.handlers.has(t)) this.handlers.set(t, []);
    this.handlers.get(t)!.push(fn);
  }

  send(m: Msg) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(m));
  }

  /** bytes waiting in the socket; the input loop skips a tick rather than queue stale input */
  get backlog() {
    return this.ws ? this.ws.bufferedAmount : 0;
  }

  private connect() {
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => {
      this.open = true;
      this.retry = 400;
      this.emit({ t: '_open' });
    };
    ws.onmessage = (e) => {
      try {
        this.emit(JSON.parse(e.data));
      } catch {
        /* ignore malformed */
      }
    };
    ws.onclose = () => {
      if (this.open) this.emit({ t: '_close' });
      this.open = false;
      setTimeout(() => this.connect(), this.retry);
      this.retry = Math.min(5000, this.retry * 1.6);
    };
  }

  private emit(m: Msg) {
    for (const fn of this.handlers.get(m.t) ?? []) fn(m);
  }
}
