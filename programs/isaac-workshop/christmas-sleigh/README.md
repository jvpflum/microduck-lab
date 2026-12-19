# Christmas sleigh run

A path-traced Omniverse scene: five MicroDucks in harness pull a sixth one, dressed as
Santa, on a sleigh full of presents through a snowy forest. It is a holiday video card,
**not** a locomotion result. It sits next to the [Halloween seasonal work](../SEASONAL_THEMES.md)
but shares no code with it: Halloween overlays an existing attic, this set is built from nothing.

There is also a [browser game](browser-game/README.md) made from this scene.

Nothing here downloads or ships the robot model, NVIDIA assets, Poly Haven files, the rack
faceplate image or rendered frames. Supply those yourself.

## How it works

| Step | File | Runs in | Output |
|---|---|---|---|
| 1. Fetch trees, lanterns, textures | `fetch.py` | any Python 3 | `assets/` |
| 2. Model the sleigh, hats, antlers, harness, presents, cabin | `props.py` | Blender 5.x, headless | `props/*.usdc` |
| 3. Sculpt the two dogs and grow their coats | `dogs.py` | Python with scikit-image, SciPy, Pillow | `dogs/` |
| 3b. Draw the knitting, wrapping paper, gingerbread and packed snow | `textures.py` | Python with NumPy, Pillow | `ph/`, copied into `assets/ph/` |
| 3c. Paint the signs on the train | `signs.py` | Python with Pillow | `sign_*.png`, copied into the working folder |
| 4. Simulate the sleigh run | `sim.py` | MuJoCo 3.10, ONNX Runtime, the Arena package | `sim/*.npz` |
| 5. Assemble the stage | `build_scene.py`, which runs `rack.py`, `xmas.py` and `more.py` | Isaac Sim's bundled USD | `scene.usdc`, `rig.json`, `strip.npz` |
| 6. Play the recording and path trace | `shots.py` | Isaac Sim 6.0.1 | PNG frames |
| 7. Score and edit | `mix.py`, `title.html`, `edit.sh` | Python, a browser, ffmpeg | the finished video |
| 8. Make copies to share | `export.sh` | ffmpeg | LinkedIn, 4K HEVC and 1080p versions |

**The motion is simulated.** Each of the five pulling ducks runs the Arena walking policy at
50 Hz on 200 Hz MuJoCo physics, with the same torque-motor servo model as the Arena. The traces
only pull when they are taut. The presents are loose bodies. The renderer only plays the
recording back; it does not run physics.

**What is staged.** The sleigh can slide, bob, pitch and roll but not yaw or drift sideways. Santa
is fixed to the seat and moves its joints on a script. One present gets a deliberate nudge so that
it falls off on cue. Two that fell off before the first shot are hidden. The train
and its steam, the dogs, the hopping penguins, the waving snowman, the marching nutcrackers, snowfall,
powder, stardust, the comet and the star bursts are animation written in `shots.py`. The onlookers move
in time with the 126 bpm music.

## Set it up

The build and render scripts use Windows paths and were run on Windows with an RTX 5090.

| Variable | Meaning |
|---|---|
| `XMAS_ROOT` | Working folder. Copy the scripts into it. |
| `XMAS_ISAAC_CACHE` | `<Isaac Sim venv>\Lib\site-packages\isaacsim\extscache` |
| `XMAS_DUCK_USD` | Your MicroDuck USD with named links, such as the one the attic scene uses |

`rack.py` also expects `tex\rack_front.png`, a front view of a 22U rack. Any image works.
Put a name in `name.txt` to engrave it on the sleigh; without it the sleigh says Merry Christmas. The
lettering uses the Taviraj font (SIL Open Font License).
The chosen simulation goes to `sim\final.npz`. `sim.py` needs the Arena's `arena` package and
`BEST_alpha_walking.onnx` beside it. Run:

```text
python sim.py T=32 stop=23 bx=1.6 v=.40 bump=.007 gf=.4 seed=1 fl=.19 gx=-.225 gy=-.045 gz=.47 ng=10 nv=-.35,-.75,1.7,2,-2,2
python build_scene.py
python shots.py out=out\test frames=60 spp=48              one test frame from every shot
python shots.py out=out\still w=3840 h=2160 spp=192 blend=.04 still=4k t=9.5 dx=1.36
python shots.py out=out\film w=3840 h=2160 spp=96          all 792 frames in 4K; resumes if stopped
python shots.py out=out\stills w=3840 h=2160 spp=192 views=views.json   a list of still cameras
```

More options: `scene=` opens a layer on top of the scene, `only=` picks cameras from a `views=` list, `sharp=1` loads every
texture at full size for 4K close-ups, `pick=A:60,E:205` renders single frames, `cam=x,y,z,tx,ty,tz,focal` sets a free
camera, `gum=`, `spark=`, `night=`, `bloom=` and `glow=` tune the lights.

## From frames to a finished video

The card is six shots, 792 frames at 25 frames a second, 31.68 seconds.

1. **Titles.** Open `title.html#a` and `title.html#b` in headless Chrome with a transparent background. For 4K
   frames use a 1920x1080 window at twice the pixel density, or the text does not match the frames:
   `chrome --headless --default-background-color=00000000 --force-device-scale-factor=2 --window-size=1920,1080 --screenshot=title_a.png "file:///.../title.html#a"`
2. **Sound.** `mix.py` writes `mix.wav`: the generated music, bells and quacks with the voiceover on top.
   `edit.sh` levels it to -16 LUFS.
3. **Edit.** Put the frames in `film/` and run `CRF=12 OUT=card-master.mp4 sh edit.sh`. Keep this master.
4. **Copies.** `sh export.sh card-master.mp4` makes all three. Always export from the master, not from another copy.

Falling snow and twinkling lights are hard to compress. Against one original frame, the master measured
38.8 dB, the 125 MB 4K copy 36.3 dB, and a copy squeezed to 19 MB only 27.0 dB, with blocks in the scarves and snow.
For sharing, send a link to a big file instead of a small file. Social sites normally compress a video again, so upload
the largest version they accept.

For a private watch page, one HTML file with a `<video>` element is enough. List the HEVC copy first and the H.264
master second, so each browser picks the one it can play. The server has to support range requests, or seeking fails.

## Things worth knowing

- Build at real size in metres with Z up. A MicroDuck is about 25 cm tall, so depth of field and
  snowflake size only look right at true scale.
- Path tracing tinted ground below z = 0 in blotches. Lifting `/World` by 0.6 m removed them.
  The cause in the renderer was not found.
- Presents exploded out of the sleigh until the hidden collision walls were thicker and the solver
  ran 40 iterations.
- The ducks fell within a second until the actuators were changed to torque motors with the
  Arena's fitted armature and friction.
- Glowing things need a darker scene, not just more power. The sky and the three area lights run at
  58% and a soft halo is added to bright, saturated pixels after the render.
- Millions of needles and flakes are cheap as instances or curves. Give repeated things a
  `PointInstancer`.
- The renderer fills in concave polygons. Triangulate them first, or a curved cut-out gets covered.
- Opening a stage resets the path tracer to 64 samples per pass, whatever you set before. Set the
  sampling after the stage loads, and after the first capture: Replicator notes its pass count at that
  first capture, and lowering the samples earlier made every later frame much slower. On an RTX 5090 a
  4K frame went from 54 s to 12 s at 48 samples and 23 s at 96.
- At 4K, small spheres with 10 or 12 sides show flat edges. Instances are cheap, so use 28.
- Animate on the session layer, so the saved stage stays clean.
- Short fur works as curves if every strand has one plain color. A texture lookup per strand came out
  gray. The coat is sorted into 40 shades, one curve prim and one material per shade, about 480,000
  strands 2 to 3 mm long on each dog, over skin painted in the same colors.
- A knitted scarf needs stitches that follow the scarf. Give the tube its own UVs, sized so a whole
  number of stitches goes round, instead of projecting a photo of fabric.
- Toys built from plain boxes and cylinders look bland up close, however good the light is. What fixed the
  train was rounded edges, spoked wheels with rods that move, gold trim, small signs and a different load in
  each wagon. `rbox`, `ring`, `hair` and `twist` in `more.py` are the builders for this.
- Wheels that turn at the true speed seem to flicker or run backwards at 25 frames a second. The train's turn
  at 45% of it, about 17 degrees a frame.
- For clean candy stripes, twist the mesh so its edges follow the stripe. Coloring the faces of a straight tube
  leaves a jagged line.
- A 4K render takes hours, so start it as its own process on the render machine, not through a remote shell. The
  first long render died with the connection. `shots.py` skips frames that exist, so running it again continues.
- Two 4K renders at once ran out of memory on a 32 GB card. Check that the GPU is free first.
- Before a long render, take a few small frames from every shot with `pick=`. Moving one prop can block a camera.
- Plain surfaces stand out next to textured ones. Giving each material a little grain did more for
  the picture than more lights.

For props made from a text prompt, and how one was brought up to this scene's standard, see
[Text to 3D props](../text-to-3d/).

## Credits

Trees and lanterns: NVIDIA Omniverse sample assets. Textures: Poly Haven (CC0). MicroDuck: Pollen
Robotics and the MicroDuck community; see the [scene source map](../scene/SOURCE_MAP.json). All other
props, the night sky, the patterns, the quacks and the music are generated by the code here. The tune is the
"Jingle Bells" chorus (James Pierpont, 1857, public domain). The voice was made with Kokoro.

## Validation

The Python files compile. There are no automated tests for this scene. Frames were checked by eye.
