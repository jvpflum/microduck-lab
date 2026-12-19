// Video: NVIDIA's WebRTC streaming library talking to Kit's livestream (signalling on 49100, media over UDP).
// We only use it for pictures; the camera is driven over our own control channel, so the library's own input
// forwarding never sees the mouse (the capture layer sits on top of the video).
import * as Lib from '@nvidia/omniverse-webrtc-streaming-library';

const AppStreamer: any = (Lib as any).AppStreamer;
const StreamType: any = (Lib as any).StreamType ?? { DIRECT: 'direct' };

// Keep a handle on the library's peer connections: we ask the browser for the smallest playout buffer (the rig is
// on the LAN, so latency beats smoothing) and read real stats (bitrate, codec, loss) for the HUD.
const PCS: RTCPeerConnection[] = [];
const NativePC = window.RTCPeerConnection;
(window as any).RTCPeerConnection = class extends NativePC {
  constructor(...a: any[]) {
    super(...(a as [RTCConfiguration?]));
    PCS.push(this);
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

export type StreamEvents = {
  onReady: () => void;
  onLost: (why: string) => void;
};

export class VideoStream {
  private started = false;
  private frames = 0;
  private lastCount = 0;
  private lastT = performance.now();
  private dropped0 = 0;
  fps = 0;
  dropped = 0;

  constructor(private host: string, private ev: StreamEvents) {
    const v = this.video;
    const tick = () => {
      this.frames++;
      (v as any).requestVideoFrameCallback(tick);
    };
    if ('requestVideoFrameCallback' in v) (v as any).requestVideoFrameCallback(tick);
    setInterval(() => this.measure(), 500);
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
          const v = this.video;
          v.muted = true;
          v.play().catch(() => {});
          this.ev.onReady();
        } else if (m?.status === 'error') {
          this.ev.onLost(String(m?.info ?? 'stream error'));
        }
      },
      onStop: () => this.ev.onLost('stream stopped'),
      onTerminate: () => this.ev.onLost('stream ended'),
      onCustomEvent: () => {},
    };
    try {
      await AppStreamer.connect({ streamSource: StreamType.DIRECT, streamConfig });
    } catch (e: any) {
      this.ev.onLost(String(e?.info ?? e?.message ?? e));
    }
    return [width, height];
  }

  async reconnect(pref: string) {
    try {
      AppStreamer.stop();
      (AppStreamer as any)._stream = null;
    } catch {
      /* already stopped */
    }
    this.started = false;
    await new Promise((r) => setTimeout(r, 600));
    return this.connect(pref);
  }

  private measure() {
    const now = performance.now();
    this.fps = ((this.frames - this.lastCount) * 1000) / (now - this.lastT);
    this.lastCount = this.frames;
    this.lastT = now;
    const q = this.video.getVideoPlaybackQuality?.();
    if (q) {
      this.dropped = q.droppedVideoFrames - this.dropped0;
    }
  }
}
