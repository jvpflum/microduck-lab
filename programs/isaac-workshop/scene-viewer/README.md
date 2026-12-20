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
 │ render, lens, HUD  ◀─────────┼── WS 8212 via SSH ─┤   CameraRig: damped fly/orbit/glide  │
 └──────────────────────────────┘   (control, stats) │   auto renderer: RT2 ↔ path tracer   │
                                                     └─────────────────────────────────────┘
```

## Why it feels smooth

- **Intents, not positions.** The browser sends "move forward, turn 12 px" at 60 Hz. The rig integrates them every
  rendered frame with frame-rate-independent damping (`rig/camera.py`), so uneven Wi-Fi packets never show up as
  judder. Intents expire after 0.3 s, so a dropped connection can't leave the camera drifting.
- **Two renderers, chosen for you.** While the camera moves you see RTX Real-Time 2.0 with DLSS, at a steady 60 fps
  in 1080p and 1440p (the default) on an RTX 5090. *Retina* goes up to 4K and is sharper, but the video can lag 0.2 s. About 0.6 s after
  it stops, the viewer switches to the path tracer and refines the frame to hero quality (256 samples by default; the badge shows how far along it is),
  so a pause looks like the final film stills. *Live* and *Path traced* pin either one.
- **Lighter distant props.** A scene can list heavy props to `thin` (the Christmas trees' needles): far copies use a
  fraction of the needles, shared between trees. That took the Christmas frame from 19.5 to 9.4 ms.
- **Stand-ins for what real time can't draw.** The real-time renderer shows deep water nearly black and thin water over
  sand fully black. `live_swap.water` lists the water meshes: while moving, each shows a twin with the glossy
  `rig/live_water.mdl`, tuned to match the film look, with the same foam and ripples. The path tracer gets the real water.
  Swapping costs under 0.1 s and no extra GPU memory.
- **Instant reload.** The rig serves one viewer, and normally holds a closed page's seat for 35 s. The page hands it
  back as it leaves, so a reload takes under a second. (After a browser crash, expect the 35 s.)
- **Minimal video latency.** The client asks Chrome for a zero playout buffer on the WebRTC receiver (the rig is on
  the LAN or Tailscale), and the control socket runs with Nagle off.
- **Cinematic moves.** Shot buttons glide with a smootherstep ease and a slight crane lift, carrying focal length,
  f-stop and focus with them. *Tour* glides through every shot on a loop.
- **Honest HUD.** Stream fps (from `requestVideoFrameCallback`), render fps, control round trip, video bitrate (from
  WebRTC stats; hover for codec, jitter buffer and decode time), GPU memory, and which renderer is on screen.

## Project hub: open the page, pick a project, close it to free the GPU

`rig/hub.py` is a small, always-on service on the rig that uses no GPU. Its page lists the projects it finds across
the network: Omniverse USD scenes and Blender files under `browse_roots` and the hub's own `roots` (network shares
such as the NAS work too), grouped by folder, newest first, with previews (Kit's `.thumbs`, or the preview Blender
stores inside a `.blend`). The GPU chip shows what else is using the card before you start.

Click a project and the hub starts the RTX viewer with it (about 20 to 60 seconds; a `.blend` is first converted to
USD with headless Blender and cached until the file changes). The page turns into the viewer. *⌂ Projects* opens
another project in the same viewer. Close the tab, or press *⏻ Done*, and the viewer exits and frees the GPU; the
hub stays up for next time. The hub's own address is the app store tile.

Setup on the rig: fill in `hub` in `scenes.json` (its Tailscale address, `allow`, extra `roots`), build the client
into `hub.client`, then `mdview.ps1 hub-install` (starts at sign-in; `hub-restart`, `hub-stop`, `hub-status`). Allow
inbound TCP on the hub port from the Mac's address only. The hub answers only the networks in `allow`, sends the page
ids rather than paths, and keeps the viewer's own control channel on loopback, reached through the hub.

A root holds one project per subfolder; give it `"one": true` when the whole folder is a single project, and
`"open": "sub\\file.blend"` to choose what its card opens. Every other file is still one search away. `"cover": "picture.png"` sets its
picture. Without one, the card gets a picture of the opening shot the first time someone opens it. Requests from
other web pages are refused, and scripts stored inside a `.blend` are never run.

A scene on a network share is copied to the rig with its textures first (`mdview\cache\net`, at most 15 GB), because the
renderer can't build its texture cache from a share.

What carries over from Blender: shapes, image textures, lamps, cameras (it starts on the scene's active one) and
exposure. Procedural materials become one flat colour, roughness and glow each, because USD can't carry the nodes. Fog
boxes and anything hidden from renders are left out. Links to other `.blend` files keep their own materials as they are.

## Open any scene on the rig

*▦ Browse* (or `/`) lists every USD file under the rig's scene folders (`browse_roots` in `scenes.json`), newest
first, with Kit's saved previews where a file has one. Type to search, pick a folder, tick *Props & parts* to include
single assets, and click (or press Enter) to open. A file that is one of the configured scenes opens with its shots and
settings; any other file opens at the camera it was saved with, offers its own cameras as shots, and adds a *whole
scene* shot framed from the front-left. Travel speed and clipping are sized to the scene, a file without lights gets a
plain sky and sun (nothing is written to the file), and Y-up files work too. The first visit to a scene can take a
couple of minutes while the rig compiles its materials; after that it is seconds. `browse_skip` lists folder names to
leave out of the scan, such as big asset libraries. If a file can't be opened, the viewer says why and goes back
to the scene you were in. The page only ever sends an id from the scan, never a path, so it can't read other files.

## Controls

| | |
|---|---|
| Click the picture | Capture the mouse and fly (Esc releases) |
| W A S D / arrows | Move · Q/E or Space: down/up · Shift: 4× |
| Scroll | Fly: travel speed · Orbit: dolly |
| O | Toggle orbit (drag to circle the point you were looking at) |
| 1–9, [ ] | Glide to a shot · T: tour · B: save this view as a shot |
| / | Browse every scene on the rig · ⏻: done, free the GPU now |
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
the GPU. Closing the browser tab does the same: the viewer exits on the rig about 45 seconds after the last tab
closes (long enough to survive a reload), so it never sits on GPU memory, and *⏻ Done* in the viewer stops it at once.

On the rig, once:

1. Copy `rig/` somewhere and make `rig/scenes.json` from `scenes.example.json` (paths, per-scene speed and settings).
2. Bake a posed moment of each animated scene. The Christmas scene's poses live in the render script, so
   `shots.py views=views.json only=ducks-three-quarter bake=viewer_scene.usda out=out\bake` writes
   `viewer_scene.usda` (scene + that moment's poses, lights and particles) without rendering. A scene that is already
   still, like the beach, can be opened directly.
3. Allow inbound 49100/tcp and 47998/udp in the firewall, from the Mac's address only. Leave 8212 closed: the control
   channel has no login, listens on the rig's own loopback, and reaches the Mac through the SSH tunnel `mac/mdview`
   opens. If the video still can't connect, look for inbound *Block* rules named `python.exe`: Windows adds them by
   itself the first time an unknown program listens, and a block beats any allow.

`rig/mdview.ps1 start|stop|status|gpu` does the rig side by hand.

## Files

| Path | What |
|---|---|
| `rig/viewer_app.py` | Isaac Sim app: livestream, scene loading with progress, camera, renderer switching, stills |
| `rig/camera.py` | Fly / orbit / glide camera, pure Python and unit tested (`tests/`) |
| `rig/live_water.mdl` | Glossy stand-in for refracting sea water in real-time mode |
| `rig/hub.py` | Always-on project hub: lists projects, converts Blender files, starts and stops the viewer |
| `rig/blend_export.py` | Runs inside Blender: writes the open `.blend` as USD the viewer can draw |
| `rig/nearby.py` | Copies a scene and what it uses off a network share before it is opened |
| `rig/ctlserver.py` | Standard-library WebSocket + read-only HTTP for stills, on its own thread |
| `rig/mdview.ps1` | Start / stop / status on Windows |
| `client/` | Vite + TypeScript client, no framework |
| `mac/mdview` | One-command launcher |

## Limits

- One viewer at a time (Kit livestream serves one client).
- Christmas is a frozen moment; the sleigh run itself still comes from `shots.py`. Scenes with authored time samples
  get a play bar when their entry in `scenes.json` says `"timeline": true`.
- The viewer shares the GPU. It uses roughly 12 GB at 1080p; a long render beside it slows down.

## Status (December 19, evening)

Verified in Chrome on the Mac, over Tailscale: both scenes at 60 fps in 1440p with no lost packets, the path-traced refine
when the camera stops (about 10 to 17 s to finish, 7 to 13 fps while it refines), scene switching, shot glides, tour, orbit,
*Save view*, stills, and sub-second reloads, at about 12 GB of GPU memory.

- 4K was only tried on the rig itself, where the video lagged by up to 0.2 s.
- The live water is a match by eye: shallow water shows less of the sand below it than the path-traced picture.
- Orbit has no collision check, so a wide swing can pass through scenery.
- The gamepad has not been tried yet.
