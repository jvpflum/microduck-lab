// Video: NVIDIA's WebRTC streaming library talking to Kit's livestream (signalling on 49100, media over UDP).
// We only use it for pictures; the camera is driven over our own control channel, so the library's own input
// forwarding never sees the mouse (the capture layer sits on top of the video).
import * as Lib from '@nvidia/omniverse-webrtc-streaming-library';

const AppStreamer: any = (Lib as any).AppStreamer;
const StreamType: any = (Lib as any).StreamType ?? { DIRECT: 'direct' };

// Data channels, so the page can say goodbye by itself. The library's own terminate() does its work in later tasks,
// which a closing page never gets to run.
const CHANNELS: RTCDataChannel[] = [];
const dcSend = RTCDataChannel.prototype.send;
RTCDataChannel.prototype.send = function (this: RTCDataChannel, ...a: any[]) {
  if (!CHANNELS.includes(this)) CHANNELS.push(this);
  return (dcSend as any).apply(this, a);
};

// Keep a handle on the library's peer connections: we ask the browser for the smallest playout buffer (the rig is
// on the LAN, so latency beats smoothing) and read real stats (bitrate, codec, loss) for the HUD.
const PCS: RTCPeerConnection[] = [];
const NativePC = window.RTCPeerConnection;
(window as any).RTCPeerConnection = class extends NativePC {
  constructor(...a: any[]) {
    super(...(a as [RTCConfiguration?]));
    PCS.push(this);
    this.addEventListener('datachannel', (e) => CHANNELS.push(e.channel));
    this.addEventListener('track', (e: RTCTrackEvent) => {
      try {
        (e.receiver as any).jitterBufferTarget = 0;
        (e.receiver as any).playoutDelayHint = 0;
      } catch {
        /* older browsers */
      }
    });
  }
};

(window as any).__mdviewStream = AppStreamer; // for tests

export type NetStats = { mbps: number; codec: string; lost: number; jitterMs: number; decodeMs: number };
let prevBytes = 0, prevT = 0;
export async function netStats(): Promise<NetStats | null> {
  const pc = PCS.filter((p) => p.connectionState === 'connected').pop();
  if (!pc) return null;
  const rep = await pc.getStats();
  let out: NetStats | null = null;
  const codecs = new Map<string, string>();
  rep.forEach((r: any) => { if (r.type === 'codec') codecs.set(r.id, String(r.mimeType || '').replace('video/', '')); });
  rep.forEach((r: any) => {
    if (r.type === 'inbound-rtp' && r.kind === 'video') {
      const t = r.timestamp, b = r.bytesReceived;
      const mbps = prevT ? ((b - prevBytes) * 8) / ((t - prevT) * 1000) : 0;
      prevBytes = b; prevT = t;
      out = {
        mbps,
        codec: codecs.get(r.codecId) ?? '',
        lost: r.packetsLost ?? 0,
        jitterMs: r.jitterBufferEmittedCount ? (1000 * r.jitterBufferDelay) / r.jitterBufferEmittedCount : 0,
        decodeMs: r.framesDecoded ? (1000 * r.totalDecodeTime) / r.framesDecoded : 0,
      };
    }
  });
  return out;
}

/** Hand the rig's only seat back, synchronously. Without this the next visit waits about 35 s. */
function goodbye() {
  const open = CHANNELS.filter((c) => c.label === 'control_channel' && c.readyState === 'open');
  for (const c of open) dcSend.call(c, JSON.stringify({ exitMessage: { code: 0 } }) as any);
  if (!open.length) return;
  const t = performance.now(); // the network thread sends it; give it a moment before the page dies
  while (performance.now() - t < 120);
}

export type StreamEvents = {
  onReady: () => void;
  onLost: (why: string) => void;
};

export class VideoStream {
  private started = false;
  private watchdog = 0;
  private life = 0;
  private leaving = false;
  private stalled = 0;
  private frames = 0;
  private lastCount = 0;
  private lastT = performance.now();
  private dropped0 = 0;
  fps = 0;
  dropped = 0;

  constructor(private host: string, private ev: StreamEvents, private paused: () => boolean) {
    const v = this.video;
    // count what the browser showed, not our callbacks: two frames close together share one callback
    const tick = (_: number, meta: { presentedFrames: number }) => {
      this.frames = meta.presentedFrames;
      (v as any).requestVideoFrameCallback(tick);
    };
    if ('requestVideoFrameCallback' in v) (v as any).requestVideoFrameCallback(tick);
    setInterval(() => this.measure(), 500);
    // The rig serves one viewer at a time: hand the seat back when the page goes, or the next visit waits for a timeout.
    window.addEventListener('beforeunload', () => {
      this.life++;
      goodbye();
    });
  }

  get video() {
    return document.getElementById('remote-video') as HTMLVideoElement;
  }

  size(pref: string): [number, number] {
    const w = window.innerWidth, h = window.innerHeight;
    const aspect = w / h;
    let H = pref === '1080' ? 1080 : pref === '1440' ? 1440 : Math.round(h * Math.min(2, devicePixelRatio || 1));
    H = Math.min(2160, Math.max(540, H));
    let W = Math.round((H * aspect) / 8) * 8;
    if (W > 3840) { W = 3840; H = Math.round(W / aspect / 8) * 8; }
    return [W, H - (H % 8)];
  }

  async connect(pref: string) {
    // After a crash the rig holds the old seat for about half a minute; the library waits that out and tries again.
    // Trying sooner only renews the hold, so this is a last resort.
    clearTimeout(this.watchdog);
    this.watchdog = window.setTimeout(() => !this.started && this.restartPage(), 45000);
    const life = ++this.life; // callbacks of a stream we closed ourselves are not news
    const lost = (why: string) => life === this.life && this.ev.onLost(why);
    const [width, height] = this.size(pref);
    const streamConfig = {
      videoElementId: 'remote-video',
      audioElementId: 'remote-audio',
      authenticate: true,
      maxReconnects: 20,
      signalingServer: this.host,
      signalingPort: 49100,
      mediaServer: this.host,
      nativeTouchEvents: false,
      cursor: 'free',
      width,
      height,
      fps: 60,
      onUpdate: () => {},
      onStart: (m: any) => {
        if (m?.action === 'start' && m?.status === 'success' && !this.started) {
          this.started = true;
          sessionStorage.removeItem('mdview.tries');
          const v = this.video;
          v.muted = true;
          v.play().catch(() => {});
          this.ev.onReady();
        } else if (m?.status === 'error') {
          lost(String(m?.info ?? 'stream error'));
        }
      },
      onStop: () => lost('stream stopped'),
      onTerminate: () => lost('stream ended'),
      onCustomEvent: () => {},
    };
    try {
      await AppStreamer.connect({ streamSource: StreamType.DIRECT, streamConfig });
    } catch (e: any) {
      lost(String(e?.info ?? e?.message ?? e));
    }
    return [width, height];
  }

  /**
   * Start over with a fresh page. A half-open attempt can't be cancelled from here: the library keeps it alive and it
   * later takes the rig's only seat from the stream that works. The camera lives on the rig, so nothing is lost.
   */
  restartPage() {
    if (this.leaving) return;
    this.leaving = true;
    const n = Number(sessionStorage.getItem('mdview.tries') || 0) + 1;
    sessionStorage.setItem('mdview.tries', String(n));
    setTimeout(() => location.reload(), Math.min(5000, 300 * n)); // beforeunload says goodbye
  }

  async reconnect(pref: string) {
    this.life++;
    try {
      await AppStreamer.terminate(false);
    } catch {
      /* never connected */
    }
    (AppStreamer as any)._stream = null;
    this.started = false;
    await new Promise((r) => setTimeout(r, 300));
    return this.connect(pref);
  }

  private measure() {
    const now = performance.now();
    this.fps = (Math.max(0, this.frames - this.lastCount) * 1000) / (now - this.lastT); // a new stream counts from 0
    this.lastCount = this.frames;
    this.lastT = now;
    // the rig sends frames even when nothing moves, so a long silence means the stream died without saying so
    const quiet = this.started && this.fps === 0 && document.visibilityState === 'visible' && !this.paused();
    this.stalled = quiet ? this.stalled + 1 : 0;
    if (this.stalled > 8) this.ev.onLost('no picture');
    const q = this.video.getVideoPlaybackQuality?.();
    if (q) {
      this.dropped = q.droppedVideoFrames - this.dropped0;
    }
  }
}
