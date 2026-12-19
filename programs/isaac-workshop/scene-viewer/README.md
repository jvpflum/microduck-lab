# Scene viewer: fly through the Omniverse scenes from a Mac

Omniverse needs an RTX GPU, so the scene stays on the render rig and the Mac gets a live video of it. The viewer is
built for smooth, low-latency exploration rather than for editing:

```text
 Mac browser (localhost:5180)                         Render rig (RTX)
 ┌──────────────────────────────┐   WebRTC video     ┌─────────────────────────────────────┐
 │ <video>  ◀───────────────────┼── H.264/HEVC ──────┤ Kit livestream (NVENC)               │
 │ capture layer: keys, mouse,  │   49100/tcp signal │   ▲                                 │
 │ gamepad → intents @60 Hz ────┼── 47998/udp media  │   │ renders /Viewer/Cam every frame  │
 │ glass UI: scenes, shots,     │                    │ viewer_app.py main loop              │
 │ render, lens, HUD  ◀─────────┼── WebSocket 8212 ──┤   CameraRig: damped fly/orbit/glide  │
 └──────────────────────────────┘   (control, stats) │   auto renderer: RT2 ↔ path tracer   │
                                                     └─────────────────────────────────────┘
```

## Why it feels smooth

- **Intents, not positions.** The browser sends "move forward, turn 12 px" at 60 Hz. The rig integrates them every
  rendered frame with frame-rate-independent damping (`rig/camera.py`), so uneven Wi-Fi packets never show up as
  judder. Intents expire after 0.3 s, so a dropped connection can't leave the camera drifting.
- **Two renderers, chosen for you.** While the camera moves you see RTX Real-Time 2.0 with DLSS. About 0.6 s after
  it stops, the viewer switches to the path tracer and refines the frame to hero quality (512 samples by default),
  so a pause looks like the final film stills. *Live* and *Path traced* pin either one.
- **Minimal video latency.** The client asks Chrome for a zero playout buffer on the WebRTC receiver (the rig is on
  the LAN or Tailscale), and the control socket runs with Nagle off.
- **Cinematic moves.** Shot buttons glide with a smootherstep ease and a slight crane lift, carrying focal length,
  f-stop and focus with them. *Tour* glides through every shot on a loop.
- **Honest HUD.** Stream fps (from `requestVideoFrameCallback`), render fps, control round trip, video bitrate (from
  WebRTC stats; hover for codec, jitter buffer and decode time), GPU memory, and which renderer is on screen.

## Controls

| | |
|---|---|
| Click the picture | Capture the mouse and fly (Esc releases) |
| W A S D / arrows | Move · Q/E or Space: down/up · Shift: 4× |
| Scroll | Fly: travel speed · Orbit: dolly |
| O | Toggle orbit (drag to circle the point you were looking at) |
| 1–9, [ ] | Glide to a shot · T: tour · B: save this view as a shot |
| P | Save a still on the rig (link appears) |
| R | Render panel · L: cycle Live / Auto / Path traced |
| H / F | Hide UI / fullscreen |
| Gamepad | Left stick move, right stick look, triggers down/up, A/B next/previous shot, bumpers speed, Y orbit |

## Run it

On the Mac, once: create `~/.mdview` with `RIG_SSH`, `RIG_HOST` and `RIG_DIR` (see `mac/mdview`), then

```bash
programs/isaac-workshop/scene-viewer/mac/mdview          # default scene
programs/isaac-workshop/scene-viewer/mac/mdview beach    # pick a scene
```

It builds the client the first time (Node 20+; the NVIDIA streaming package comes from NVIDIA's npm registry, set in
`client/.npmrc`), checks the rig's GPU and asks before starting beside someone else's render, starts the viewer as a
scheduled task on the rig, serves the client on `localhost:5180`, and opens Chrome. Ctrl-C stops the viewer and frees
the GPU; it also exits by itself after 30 minutes with nobody connected.

On the rig, once:

1. Copy `rig/` somewhere and make `rig/scenes.json` from `scenes.example.json` (paths, per-scene speed and settings).
2. Bake a posed moment of each animated scene. The Christmas scene's poses live in the render script, so
   `shots.py views=views.json only=ducks-three-quarter bake=viewer_scene.usda out=out\bake` writes
   `viewer_scene.usda` (scene + that moment's poses, lights and particles) without rendering.
3. Allow inbound 49100/tcp, 47998/udp and 8212/tcp from the Mac's network in the firewall.

`rig/mdview.ps1 start|stop|status|gpu` does the rig side by hand.

## Files

| Path | What |
|---|---|
| `rig/viewer_app.py` | Isaac Sim app: livestream, scene loading with progress, camera, renderer switching, stills |
| `rig/camera.py` | Fly / orbit / glide camera, pure Python and unit tested (`tests/`) |
| `rig/ctlserver.py` | Standard-library WebSocket + read-only HTTP for stills, on its own thread |
| `rig/mdview.ps1` | Start / stop / status on Windows |
| `client/` | Vite + TypeScript client, no framework |
| `mac/mdview` | One-command launcher |

## Limits

- One viewer at a time (Kit livestream serves one client).
- Christmas is a frozen moment; the sleigh run itself still comes from `shots.py`. Scenes with authored time samples
  get a play bar.
- The viewer shares the GPU. It uses roughly 10–16 GB at 1440p; a long render beside it slows down.
