# Look guide: code-built MicroDuck scenes in Omniverse (and Blender)

This guide is for an agent that has to make a new scene in the same look as the MicroDuck Halloween attic,
the Christmas sleigh run and the beach, with no other context. Everything is built from code at real scale,
path traced, checked by eye on test frames, and only then rendered in 4K.

Where a value is quoted, it was read from the code in `programs/isaac-workshop/beach/` or
`programs/isaac-workshop/christmas-sleigh/` (the file is named). "Verified" means it was rendered and looked at;
"suggestion" means it has not been tried yet.

## 0. Standard order: polish every element on its own before any scene render

The owner's rule (2026-12-20): **polish each individual element before moving to renders or videos.** Scene stills and films come
last, after every element has been judged on its own and approved.

1. **Inventory.** List every element of the set and of any new set the film needs (see the list below for the beach).
2. **Asset cards.** Render each element (or a group of small ones) alone with `card.py`: a grey 18 % studio sweep, a warm key,
   a cool fill and a strong rim (three distant lights) plus the scene's sky HDR; three angles that frame the whole thing and a
   macro close-up; 1920x1080, about 96 spp. One contact sheet per group (`sheet.py`), shared as a 1080p JPEG.
   ```
   go.bat card.py name=cooler prims=Cooler macro=.5,.5,.85 mf=85
   go.bat render.py scene=cards\cooler.usda cams=cards\cooler.json out=out\cards\cooler w=1920 h=1080 spp=96
   ```
   `macro` is the macro target as a fraction of the box (x, y, z), `mf` the focal length, `md` the distance, `extra` copies
   prototypes the asset references by path (palm fronds).
3. **Polish until it holds up at macro distance.** Per element, check and write down:
   - no gaps, floating parts or intersections (joins overlap 1 to 2 mm);
   - built the way the real thing is built (a spade's shaft goes into a socket, a crown cap is crimped, a palm frond is a
     rachis with many separate leaflets);
   - a believable material: grain or texture at the right scale, wear, edge highlights, colour variation, translucency for
     thin leaves and ice;
   - the right size against the 25 cm duck;
   - nothing repeats (each copy seeded differently).
4. **Show each batch, collect feedback, fix, show again.** Start with whatever the owner has flagged.
5. **Only then:** scene test frames, 4K stills, and last the film.

Beach inventory (v6): each duck and its accessories (hats, glasses, leis, snorkel mask, swim rings, surfboard); umbrella(s); deck
chairs; towels; cooler and contents (bottles, ice pops, snack bag, cracker tray, coconut drink and straw, cup holder); buckets;
spades; beach ball; sandcastle, flags and moat; palms (trunks, fronds, coconuts, roots, fibre boot); lifeguard tower; surfboards in
the rack; sign; driftwood; shells, starfish, pebbles, weed and kelp at the tide line; rocks and headlands; sand, dunes and grass;
the wave, foam, spray and swash; the sky; the lifeguard duck at the tower (cap, shades, whistle lanyard, rescue tube with leash); the volleyball game behind the castle (rope court on stakes, wooden posts with guy ropes, knotted net, panelled ball, four players in two team colours: spiking, setting, diving, waiting); a Reachy Mini robot buried to the neck in a sand mound with shells and a bucket (model from Pollen Robotics' reachy_mini repository, Apache-2.0). Film sets: the workshop (bench, laptops, "out of office" sign), the postcard card, and
the sunset relight.

## 0b. Simulate first

The owner's rule (2026-12-20): **use as much physics as we can.** Before placing anything by hand, ask whether a simulation can
put it there. Write down, for every element, whether it is simulated or still staged.

| Element | How it is made now | Status |
|---|---|---|
| Wave, barrel, foam, spray, swash | 3D FLIP solver in Warp (`wave.py`), 87.5 fps; foam and spray from the sim's own particles | simulated |
| Surfer's board | seated on the sim's water surface under its footprint, every frame (`seat()` in `motion.py`, `seat_board` in `build.py`); tilt capped at 36° | simulated, pose staged |
| Sand stuck to the cooler | 60 000 grains kicked off the beach fly ballistically with gravity, drag and an onshore breeze; a grain that hits the cooler sticks with a probability set by a wetness map (wet base, drip trail under the drain plug, dry above); grains landing on the rim rest; wet grains clump (`snacks.cooler`) | simulated |
| Berm round the cooler | the 3 mm the cooler was set into the sand is pushed out into a ridge round the base, volume conserved | simulated (analytic) |
| Grains in the rope handles, on the lid | sampled along the rope, more at the low point; lid grains where a hand opened it | staged by rule |
| Loose sand grains near close-up cameras | 0.1-0.8 mm lognormal sizes, mineral mix (quartz, feldspar, magnetite, shell, tan), random orientation | staged by rule |
| Footprints, crumbs at the castle | placed from the ducks' foot positions; crumbs fall just outside each print's rim | staged by rule |
| Props on the sand (cooler, bucket, spade, ball, shells, towels) | set down by height lookup, sunk a few mm | staged; rigid-body settling is next |
| Towels, flags, umbrella canopy, chair sling | built shapes | staged; cloth sim is next |
| Palms and grass in wind | static | staged; wind sway for the film is next |
| Swim ring and floating duck | sampled on the sim water each frame | simulated |
| Surf (v6.1) | continuous irregular sea: the paddle is driven by a JONSWAP spectrum (Hs 0.34 m, Tp 3.6 s at the set's scale, 80 components, random phases, Biesel stroke per wave) and swings about its rest place, so there is no net inflow and no flood; sets and lulls come out of the spectrum | simulated |
| Volume keeping in the FLIP solver | each liquid cell adds a small divergence target from its particle count (crowded cells spread, thin ones gather): FLIP otherwise loses or piles water over a 45 s run | simulated |
| Footprints washed away | the solver adds up bed shear above a threshold (tau = rho Cf u^2) at every bed cell; a print keeps exp(-work) of its depth; the time the water last covered each cell drives wet-to-dry | simulated |
| Flags (castle, tower) | cloth by position-based dynamics: stretch, shear and bend links, the cloth's real weight (110 g/m^2), wind pressure on each patch from the wind relative to it, the pole edge held (`windcloth.flag_cloth`) | simulated |
| Wind | one field for the beach: direction, mean speed and travelling gusts (`windcloth.gust(t, x, y)`), read by flags now; palms, grass, towels, spray and clouds to follow | simulated (shared) |
| Volleyball net | knotted netting as a cloth sim: strands that do not stretch past 3 % slack, gravity, a steady breeze with a gust, top band and side ropes held | simulated |
| Volleyball | flight from setter to spiker integrated with gravity, quadratic drag and Magnus lift; the set (time across, lift) is found by shooting until the simulated flight meets the spiker's hitting point | simulated |
| Sand thrown by the dive | 900 grains on ballistic arcs from the dive point, caught at one instant | simulated |
| Mound round the buried robot | the angle-of-repose cone (34 degrees) with crumble noise, the equilibrium a slumping heap reaches | simulated (analytic) |

Next to move from staged to simulated: rigid-body settling of all props (PhysX or MuJoCo), cloth for towels and flags, wind for palms
and grass, kicked-sand particles when ducks walk in the film, sand clinging to wet duck feet near the water.

## 1. Rules that never change

- **Real scale.** Metres, Z up, `metersPerUnit = 1`. The MicroDuck is a 25 cm robot; its USD comes from the
  workshop inputs (not in this repo; see the scene READMEs for where it is fetched from). A sandcastle is 20 cm,
  a bucket 6 cm, a wave 0.3 to 0.6 m, a grain of sand 0.2 to 0.5 mm. Scale decides how light, depth of field,
  foam and grain read, so never cheat it.
- **Code-built assets.** Every prop is a Python function that writes USD meshes (`kit.py` helpers: `lathe`,
  `tube`, `rbox`, `slab`, `grid`, `loft`, `inst`). The owner's verdict on text-to-3D: fully generated props were not
  as good as hand-built ones; a generated body with hand-built parts worked. Keep generated assets out of scenes
  unless asked.
- **Lift the set.** The RTX renderer tints anything below z = 0, so every scene is moved up (`LIFT = 8` m on the
  beach, 0.6 m in the sleigh scene) after it is built.
- **Test, look, then 4K.** Small test frames (1280x720 or 1920x1080, 64 to 128 spp), crop the parts that matter
  at 100 %, fix, repeat. 4K only when the test frames pass the checklist below.
- **No media in the public repo.** `microduck-lab` gets code, settings and notes. Pictures, videos, family names,
  the dogs' names and the home-lab rack image stay in the private repo `text2omniverse-pipeline`.

## 2. Review checklist (what the owner has flagged)

Run this on every test frame, cropped to 100 % around each prop and duck:

1. **Things that float or pierce.** Accessories must sit on the duck (hats, glasses, leis); feet on the sand
   (soles down, sink 4 mm); a duck in a chair must sit in it; straws must touch the beak, not pass through the head
   (`build.py straw_clear` measures the clearance and prints it).
2. **Gaps in props.** Handles must be one piece with their part (the spade's grip once floated off its shaft);
   bucket wires must end in their lugs, umbrella ribs at the hub, flags in their sleeves, fins in the board.
   Overlap parts by a millimetre or two rather than leaving them just touching.
3. **Plain or plastic surfaces.** Every large surface needs detail at three scales: shape (metres), texture
   (centimetres) and grain (millimetres). Smooth sand with dots, lumpy blob castles and a uniform cyan wave were
   all rejected.
4. **Crisp, defined detail.** Edges are sharp where the real thing is sharp (trowelled sandcastle walls,
   crenellations), with small breaks and crumbs where it is not.
5. **Repetition.** No repeating waves, tiles or props: vary along the shore, rotate texture lookups, seed every
   copy differently.
6. **Glare and clipping.** Check the histogram; a sun glint is fine, a white patch on sand is not.
7. **Video only: flicker and popping.** Foam, bubbles and spray must keep their identity from frame to frame
   (seeded by particle id, carried texture coordinates), and the sampling must not change between frames.

### Pitfalls an agent hit on this project (read before editing the scripts)

- **The builders are written as long one-line statement chains** (`a = ...; b = ...; c = ...`). Never append a `# comment` in the middle of
  such a line: everything after `#` becomes comment and silently stops running. This happened four times in v5/v6 (the open-sea
  swell, the white-water mesh, the castle crumbs and the palm trunk). Put comments at the very end of the line, then run
  `python -m py_compile` and a scan for `#` followed by `; name =` on the same line.
- **Never pin a height or normal from an old simulation** in `layout.json`. The v5 surfer kept v4's `z` and ended 35 cm under the
  new, taller wave face. Place riders from the frame's own water: `face` in `layout.json` for stills, and `seat()` in `motion.py`
  for the film, both of which sample the unsmoothed surface under the board.
- **Don't build water while another job reads `water.usdc`** (`film.py static` copies prims from it and fails).
- **`render.py` calls `put()` before every capture**, which resets every setting in `cfg`. Per-view settings must go into `cfg`
  (the `iso` key does).
- **References in the set must be absolute when cards copy prims.** `card.py` writes `cards/<name>.usda`; a `./reachy.usda`
  reference then resolves under `cards/` and the robot silently vanishes (the pass-1 Reachy card showed an empty mound).
- **A hash built from `sin()` breaks into blocks in float32 MDL** at large inputs. Use an arithmetic hash (`frac(p * .1031)` ...).
  Iso-lines of value noise also follow its lattice: draw cracks from angle and length, not from a noise threshold.
- **Position-based cloth with Jacobi updates must be relaxed** (scale each correction by 0.3-0.4 where a knot has several links),
  or it explodes to NaN in a few steps and the net or flag vanishes.
- **Asset paths in copied USD**: built-in MDL modules (`OmniPBR.mdl`) are found on the search path. Only rewrite relative paths that
  exist as files.

## 3. Renderer settings (Isaac Sim 6.0.1 RTX path tracer)

From `beach/render.py` and `beach/filmrender.py` (verified, used for every still and film frame):

| setting | value |
|---|---|
| `/rtx/rendermode` | `PathTracing` |
| `/rtx/pathtracing/spp` (per pass) | 4 |
| `/rtx/pathtracing/totalSpp` | 64 tests, 256 beach 4K stills and film, 96 sleigh 4K film, 192 sleigh stills |
| `maxBounces` / `maxSpecularAndTransmissionBounces` / `maxVolumeBounces` | 12 / 24 / 8 |
| OptiX denoiser | on, `blendFactor` 0.04 (keeps 4 % of the noisy image, so grain is not smeared) |
| firefly filter | on; adaptive sampling off |
| texture streaming | off (`--/rtx-transient/resourcemanager/enableTextureStreaming=false`), `materialDb/syncLoads` on |
| tone mapping | `/rtx/post/tonemap/op` 6, `filmIso` 100, histogram (auto exposure) off |
| bloom | on, scale 0.25; lens flares off |
| depth of field | on (`/rtx/post/dof/enabled`) |

Gotchas (verified):
- Set `spp` and `totalSpp` again **after** the first capture: opening a stage resets path tracing to 64 samples
  per pass, which made sleigh frames take 54 s instead of 23 s.
- The first `rep.orchestrator.step(rt_subframes=1)` notes the pass count; then `put()` the settings and step with
  `rt_subframes = spp / 4`.
- Two 4K renders at once run out of memory on the 32 GB RTX 5090. Check that the GPU is idle first.

**Camera** (`render.py`): horizontal aperture 36 mm (full frame), vertical 36 x H / W. Focal length 16 to 45 mm per
view (`views.json`). **f-stop is multiplied by 100** in this Isaac version (`CreateFStopAttr(fstop * 100)`), so an
f/2.8 close-up is written as 280. Focus distance = distance from eye to `focus` point. Clipping 0.02 to 3000 m.
Motion blur is added in the edit (optical flow, `cut.py`, shutter 0.5), not in the renderer, because the water is a
new mesh every frame.

## 4. Light

Beach (`build.py`, `textures.py`), verified:
- **Sun**: `UsdLux.DistantLight`, intensity 9000, colour (1.00, 0.83, 0.64), angle 0.60 deg, azimuth 148 deg from +x,
  elevation 12 deg (late afternoon, low and warm, long shadows).
- **Sky**: `DomeLight`, intensity 1250, a procedural HDR (`textures.py sky()`): horizon (0.46, 0.48, 0.64) warming to
  (1.05, 0.60, 0.36) towards the sun, zenith (0.065, 0.17, 0.50), a glow round the sun, two cloud layers lit from the
  sun side, and the sun's disc painted in (distant lights are invisible to the camera, so the disc must be in the
  HDR for the camera and for glitter on water).
- The dome light reads longitude mirrored: the HDR is flipped (`c[:, ::-1]`) so its sun matches the distant light.

Sleigh scene: night, emissive bulbs (`BulbRed/Green/Gold/Blue`, emissive intensity 3200), window glow 900, flames
9000, sparkles 9000; see `christmas-sleigh/build_scene.py`.

## 5. Materials

`kit.pbr()` makes an `OmniPBR` (or `OmniPBR_ClearCoat` with `coat=True`: clearcoat weight 0.8, roughness 0.06).
Textures are projected in world space when `scale` (tiles per metre) is given. Custom looks are MDL in
`beach/beach.mdl`.

| material | how | key values |
|---|---|---|
| Duck body / accents | OmniPBR clear coat | roughness 0.30 / 0.32, colours in `kit.BODY` |
| Plastic toys | OmniPBR clear coat | roughness 0.30 |
| Vinyl (ring, ball) | clear coat + `lump_nor` | roughness 0.16, scale 2.2, bump 0.10 |
| Cloth | `weave_dif/nor` | roughness 0.88, scale 13, bump 0.7 |
| Terry towel | `terry_dif/nor` | roughness 0.97, scale 6.5, bump 1.2 |
| Wood / driftwood | `wood_dif`, `drift_dif` | roughness 0.50 / 0.85 |
| Knit (sleigh) | `knit` photo texture, colour x1.35 | roughness 0.92, bump 1.3 |
| Wrapping paper (sleigh) | `pR/pG/pW/pB/pY` textures | roughness 0.30, metal 0.12 (gold 0.35), scale 17, clear coat |
| Snow (sleigh) | `snowgrain` normal, world projected | colour (0.88, 0.91, 0.96), roughness 0.55, scale 3.2; packed snow `lumps` roughness 0.88 |
| **Sand (beach v5)** | MDL `Sand` | grain textures `sand5_*` (below), tile 0.25 m, bump 1.0, `glint_weight` 1, `glint_rough` 0.05, `dry_lift` 1.05; wet darkens to `c^1.35 x (0.90, 0.97, 1.06) x 0.60`, a water film (Fresnel 1.33, roughness 0.50 to 0.10) grows with `wet` |
| **Sandcastle (v5)** | MDL `Castle` | `castle5_*` grain, triplanar, tile 0.25 m, bump 0.55; damp foot to 6.2 cm with a wavy line, glossier (roughness 0.44) and darker |
| **Sea water** | MDL `SeaWater` | IOR 1.333; absorption (9.5, 1.25, 1.35) /m, scattering (0.9, 2.1, 1.75) /m (v5: darker, greener); milk (diffuse glow) 0.035; GGX roughness 0.0008 near, +0.010 far off for glitter; ripple normal maps 0.80 m and 0.36 m tiles; foam from the sim's particles drawn through a lace texture in carried coordinates |
| **White water (v5)** | MDL `WhiteWater` | not a skin but a scattering volume: outer shell scattering 110 to 120 /m (light goes a few cm in, edges are see-through), core 900 to 940 /m; absorption (0.9, 0.12, 0.10); IOR 1.0 surface with a 10 % bubbly sheen |
| Bottle glass (v5) | MDL `BottleGlass` | IOR 1.52, absorption per metre: green (3.2, 0.8, 2.6), amber (0.9, 3.5, 9), clear (0.9, 0.5, 0.8); 1 mm wall |
| Soda (v5) | MDL `Soda` | IOR 1.345, absorption cola (55, 140, 230), lime (40, 6, 70), orange (4, 26, 140) |
| Ice pop (v5) | MDL `IcePop` | IOR 1.31, milky coloured volume (cherry absorption (25, 520, 380), scattering ~700 /m), frost layer 0.30, `melt` makes it glossy |
| Ice cubes, drops | `OmniGlass` | IOR 1.31 / 1.333, frosting 0.04 on ice |

### Texture generators (no photos on the beach)

All in `beach/textures*.py`, NumPy + Pillow, tileable:
- `grain(n, lo, hi)`: band-passed noise, the building block for every surface.
- **Sand v5 (`textures5.py`)**: 0.25 m tile at 4096 px (0.06 mm per pixel). About 650,000 grains of 0.10 to 0.24 mm
  radius per tile, each a dome with its own colour drawn from a palette (beige quartz 72 %, clear quartz 9 %, grey
  5 %, dark heavy minerals 3.5 %, pink feldspar 4 %, shell 3 %, rust 2 %), dark seams where grains meet, and 4 % of
  grains marked as glassy facets with a random tilt (`sand5_glint`), which the MDL turns into sparkles in the low sun.
  A coarse set (`sand5c`, 0.16 to 0.42 mm, more dark grains) is blended into wind-ripple troughs by the mesh primvar
  `coarse`. The castle uses a finer packed set (`castle5`). The average colour is matched to the older sand so the
  light and wet ramps still fit.
- Sky HDR, lace and torn foam, swash bubble holes, ripples, rock, cloth weave, terry, straw, wood, labels: see the
  comments at the top of each block.

## 6. Shape detail tricks

- **Sand height field** (`build.py H`): dune ridges, wind ripples with a long back and short lee side
  (`0.5 (1 + sin(ph - 0.55 cos ph))`), mm grain displacement, swash lines, footprints with a crumbled, broken rim
  (v5: noise at 3 mm and 1 mm on the rim, bits slid in) and crumbs instanced on the rims, round the castle and round
  the toys.
- **Sandcastle v5** (`props.py`): towers are `lathe` profiles of a slightly tapered bucket with mould ridges and
  grooves every third of the height, a sharp top edge (bevel 0.7 mm), only 0.16 mm of grain displacement, carved
  arched windows (7 mm deep) and arrow slits, chips bitten out of the rim, square merlons with 0.7 mm corner radius
  (some broken), a carved stair winding round the keep, flat trowelled walls with two layer lines, a few drip-castle
  spires for contrast, and crumbs plus broken merlon bits at the foot.
- **Props are one piece**: overlap joins by 1 to 2 mm, add a collar (`lathe` with `bev`) where a shaft meets a part.

## 7. Water and waves

`beach/wave.py`: 3D FLIP on the GPU (NVIDIA Warp). Grid `dx` 0.022 m for the film (955 x 1100 x 85 cells, about
175 M particles, 2 per cell side), 0.04 m for quick tests (about 3 minutes). Domain x -17 to 4 m, periodic along the
shore over 24.2 m (copies are hidden behind headlands), still water at z = 0, depth 0.80 m offshore. A piston paddle
makes solitary waves (Goring): heights and start times `waves=.20:0,.60:3.9,.28:5.0`. Ghost-fluid free surface,
PCG pressure solve, FLIP 0.97. White water is a second particle set (spray, foam, bubbles; Ihmsen et al. 2012).
The surface mesh is a smoothed average-position level set on a finer grid, Taubin-smoothed (8 steps, then 34 where
there is no foam) so the grid never shows at 4K.

**Bathymetry** (`shore.py`), v5 values (verified by slicing test sims): a bar crest at `BARX = -2.4` m with
`BAR = 0.24` m of water over it, reached by a 1:5.5 rise; three tongues of shallower sand along the shore at
y = -9.3, 1.8 and 7.5 m (`TONGUES`), and over each tongue the bar is `BARV = 0.08` m shallower, between them
0.08 m deeper. Over the tongues the wave plunges: the lip throws forward into a barrel about 0.4 m across, then a
splash-up and a second jet; between them it only steepens and spills. These variables are set in `run.bat` so
every script sees the same sea bed. Tuned for looks: the bar depth and its variation along the shore were chosen
among three test sims for the clearest plunge; the physics (gravity, scale, water) is unchanged.

**Per-frame water build** (`sea.py`, `film.py water()`): the sim strip and its copies are welded, the open sea is
a Tessendorf FFT ocean (JONSWAP, choppy) beyond x = -10.2 m with a second, wider ocean for swell sets (v5: sets with
flat spells between); the swash sheet is a height field with a rounded 3 mm front; white water is a marching-cubes
surface of the foam particle density with billow noise, as two nested shells (v5); spray is short streaks along
each drop's velocity plus a haze of mist, drifting back in a light offshore wind (v5 `sea.feather`); foam bubbles
are instanced points; caustics are traced from the sun through the surface onto the sand and baked into the sand's
`sun` primvar.

**Temporal coherence for film** (verified in the v4 film): every drop keeps its slot number in the sim, so its
children (froth bubbles, spray streaks, mist) are seeded by `hash(id)`; foam lace is drawn in texture coordinates
carried back along the flow (`Flow.back`), with two sets that take turns and cross-fade (`flow`, `flow2`) so the
lace never stretches for ever; foam density uses one reference level for the whole film (`ref.json`).

## 8. Running on the Studio Rig

- Windows, RTX 5090 32 GB. Isaac Sim 6.0.1 Python: `%USERPROFILE%\Bramble4\ov\Scripts\python.exe` (the 6.2 venv is
  broken). Each scene folder has `run.bat` (sets env vars and runs Python) and `go.bat` (cd + run.bat).
- Long jobs are started detached with a one-off scheduled task (`schtasks /Create /SC ONCE ... & schtasks /Run`),
  never hanging off an ssh session (a film died when the Mac session ended).
- Everything is resumable: renderers skip frames that exist; `gofilm.py` keeps water frames ahead of the renderer,
  restarts it after a crash, and gives way while `UltimaOffline`, `UnrealEditor` or `iRacing` runs.
- Check the GPU before starting (`nvidia-smi`): other projects share it; never stop someone else's job.
- Water frames are ~350 MB each; keep 40 GB free on C:. Sim caches and frame sequences stay on the rig or the NAS,
  never in git.

## 9. Blender (Cycles) translation

Not yet verified end to end; these are the closest equivalents.

| Omniverse | Blender |
|---|---|
| Path tracing, 256 spp, OptiX denoiser blend 0.04 | Cycles, 256 samples, OptiX denoiser; mix 4 % of the noisy pass back in the compositor |
| maxBounces 12, specular/transmission 24, volume 8 | Light Paths: total 12, glossy 24, transmission 24, volume 8; caustics on (reflective and refractive) for water; Filter Glossy 0.3 to 0.5 for stills (0 for close-ups of glass); clamp indirect 10 |
| tonemap op 6, filmIso 100, bloom 0.25 | AgX (Base Contrast) or Filmic Medium High Contrast; exposure 0; Glare node (Fog Glow, mix -0.75) for bloom |
| fStop x 100 | use the real f-number |
| DistantLight 9000, angle 0.6 | Sun lamp, angle 0.6 deg, strength ~4 to 5 (match by a test against a grey card; Omniverse units differ) |
| DomeLight + HDR | World > Environment Texture with the same HDR (not mirrored: undo the `[:, ::-1]` flip), strength matched by test |
| OmniPBR diffuse / roughness / metallic | Principled BSDF Base Color / Roughness / Metallic |
| clear coat 0.8 / 0.06 | Coat Weight 0.8, Coat Roughness 0.06 |
| normal map + bump_factor | Normal Map node, Strength = bump_factor |
| world-projected texture (`scale` tiles/m) | Texture Coordinate Object/Generated x Mapping scale, or Box projection |
| SeaWater (IOR 1.333, absorption, scattering) | Principled BSDF Transmission 1, IOR 1.333, roughness 0.001 + Volume Scatter (density per metre = the scattering values, anisotropy 0.55) + Volume Absorption (absorption values) |
| WhiteWater shells | Principled Volume, white, density 110 (outer) and 900 (core) per metre, anisotropy 0.45; surface Transparent BSDF |
| Sand MDL (grain, glint) | Principled BSDF with the `sand5_dif` / `sand5_nor` maps; glint: add a second Glossy BSDF (roughness 0.05) with its normal tilted by `sand5_glint.xy`, mixed by `sand5_glint.z` |
| Ice pop / soda / glass | Principled BSDF transmission + Volume Absorption / Scatter with the values above |
| Mesh primvars (`wet`, `coarse`, `foam`) | Attributes on the mesh, read with an Attribute node |

Bringing the scene in: open the USD (`File > Import > USD`; materials come in as Principled approximations only,
re-create the MDL ones by the table) or, better, run the same builders with `bpy` meshes. The sim water is a
per-frame mesh: write each frame as an Alembic or a `.ply` sequence and load it with a Mesh Sequence Cache.
What will not carry over exactly: MDL `scene::data_lookup` primvar-driven layers (rebuild with Attribute nodes), the
OptiX blend factor, Omniverse's exposure scale, and RTX's handling of overlapping volumes.

## 10. Recipe: a new scene, using the beach as the worked example

1. Write the brief: what happens, who is in it, time of day, 6 to 10 camera views. Make `layout.json` (where each
   prop and duck goes) and `views.json` (eye, target, focus, f, fstop).
2. Make a scene folder on the rig, copy `kit.py`, `run.bat`, `go.bat`; set `BEACH_ROOT` (or the scene's own root).
3. Textures: `go.bat textures.py`, then the newer ones (`textures2.py`, `textures3.py`, `textures5.py`, `textures5b.py`).
4. If there is fluid: test sims at `dx=.04`, slice them (`slice2.py`), pick the bed and waves, then the full sim
   (`wave.py out=sim\film dx=.022 save=6.8 fps=87.5 T=11 film=1`, ~40 min).
5. `go.bat build.py set` (land, props, ducks: CPU only), then `go.bat build.py water sim=sim\film f=<frame>` (water
   for the stills).
6. `go.bat render.py out=out\t w=1280 h=720 spp=64 views=castle,wide` ; crop at 100 % and run the checklist.
7. 4K stills: `render.py out=out\v5 w=3840 h=2160 spp=256`.
8. Film: `go.bat motion.py`, then `go.bat gofilm.py out=out\film4k w=3840 h=2160 spp=256 n=4` (detached), then
   `cut.py` (motion blur, sound, x264 CRF 14 master) and the export script for LinkedIn, 4K HEVC and 1080p.
9. Push code and notes to `microduck-lab` (no media) and everything to the private repo.


## Added Dec 20: cards, screws, loops

These notes describe the v6 scripts, which are not in this repo yet; the ideas carry over to any scene.

- **Card exposure.** card.py now lights assets at `light=.42 dome=130`. The first cards used about twice that, which washed out wood and shell colours. Judge colour only on cards made after this.
- **Macro aiming.** `mprim=<part name>` points the macro camera at the centre of a named part (neck, binos, valve). `turn=` rotates cameras and lamps together, so any side of the asset can face the key light.
- **Duck shells and screws.** duckfix.py rebuilds normals with a 32 degree crease, then finds empty screw holes by geometry (small full cylinders seen from inside, 0.8 to 1.4 mm radius), keeps the ones a driver could reach, and sets an M2 button-head hex screw in each: 150 on the current model.
- **A sea that loops.** wave.py `loop=36` uses only wave components that fit whole cycles into 36 s. After a 12 s spin-up the forcing repeats, and loopmix.py fades the last 2 s into the first. Footprint erosion does not repeat, so prints reset at the seam.
- **Check sea level honestly.** The offshore mean in prev.py swings by about 10 cm because the sampled strip is shorter than the waves. Compare averages over 9 s or longer, and the printed water volume. Surf v3 fell about 4.6 cm between its first and last 9 s. Surf v4 (`dens=.2`) held: 9 s means between -0.3 and +1.0 cm, water volume 79.2 to 80.0 m3.
- **Sunset.** Keep SKYI near 520 with sky6; at 1250 the clouds clip to white. Rays need noise at several widths, or they look like a printed fan.
- **Footprints that the waves wash away.** wave.py adds up bed shear per cell; swash.py turns a run into tex/swash.npz; build.py gives each print its depth times exp(-wash since it was made). The still uses a different wave run for its water than for the wash history, so they agree in kind, not wave for wave.
- **Headbands and straps.** wear.py hug() casts rays at the shell and takes the convex hull per height, then forbids the band from shrinking downwards. A fitted oval left a gap all round.
- **Place tilted parts by their lowest vertex, not their bounding box.** Boxes of rotated links are too big, which left the diver and several card ducks hovering 1 to 4 cm.
- **Ice.** As a scattering volume, small cubes ran out of light bounces and came out grey. A white coated surface reads as frosted ice.
- **Disk.** A full 45 s wave run saves 40 to 80 GB. Use lite=1 for playblasts and wash history. wave.py checks free space first.
- **Towelling.** A cell texture reads as leather. props.py towel() stands about 60,000 instanced yarn loops on a thin weave, leaves a flat hem, and ties the fringe in five-cord tassels of even width. Tapered strands read as spikes.
- **Starfish.** Build the body as a height field: a smooth union of five tapered, round-tipped arms. Sink the spines a quarter of the way down so they grow out of the skin.
- **Sand ripples need mesh.** Ripples are 6 cm long. Where the grid grew past about 1 cm they blurred, so the 3.2 mm grid now runs under the volleyball court too.
- **Trampled sand.** build.py _trample() stamps about 6,000 prints over the volleyball court in random order and headings; each new print wipes out 85 % of what it lands on, and older ones are shallower. One flat noise never looks played on.
- **Washed prints lose their edges, not only depth.** foot_(w=) widens the walls and lowers the rim as the swash works on a print.
- **Worn edges and labels.** duckfix.py traces the outward creases of the dark parts and lays 0.2 mm lines on them, broken up by noise. Labels must be triangles: the hat fitting reads every mesh on the head as triangles.
- **Line up the wash history with the still.** The waterline of the still's wave run and of the wash run differ. SWSH in build.py shifts the history up the beach (set by eye, .88 m). Before that, the simulated trail lay under water and an older hand-placed trail was the one in view. Print the kept share per print, and check that the prints in frame are the ones you changed.
- **Umbrella valance.** windcloth.hung_cloth() hangs one closed strip from the canopy edge and blows it with the beach wind: inward on the windward side, outward downwind.
- **Blowing sand.** windcloth.saltation() launches 260,000 grains off the dry sand, drags them with a log-law wind and catches each at a random moment of its hop. 95 % stay below 30 mm.
- **Check the test build is yours.** schtasks ignores /Run while the task is running. Wait until it stops, delete the old log, then run; an old "SET OK" twice hid untested code.
- **Defined sand.** Random lumps as tall as the ripples (7 to 15 cm wide, 3 mm) made the sand look soft; they are now cut to about a third outside trodden ground. Ripples come from ripsim.py, a hop-and-slump model that forks and merges on its own: 6 cm near the camera, 17 cm on the dunes where the mesh is coarser. Sine-wave ripples look like corrugated iron, however much the phase is bent.
- **Preview relief in seconds.** relief.py lights H(x, y) with a low sun and saves three patches in about 10 s. Tune shape there before any full build.
- **Build set and water side by side.** `build.py set` and `build.py water` write separate files; cards55.bat runs both at once.
- **Prints pressed by real sand physics.** footsim2.py steps a webbed foot into a tray of about 0.6 million grains with Newton's implicit MPM (19 s a print). Keep `air_drag` at 1 and use `transfer_scheme=pic`: with drag 0, or with apic, the run blew up. Damp sand: cohesion 1200 Pa, friction .75; dry: 60 Pa, .65. Subtract the bed's own starting surface, feather the edge to a circle, and stamp the height map with foot_().
- **Wind sway.** windsway.py gives every frond, blade and towel cord a damped spring driven by the one gust field, saved as wind.usda. Replicator's capture ignores the timeline, so render7.py writes each frame's values into the session layer.
- **CAD meshes** need creased smooth normals (smooth() in build.py) or round bodies show facets.
- **Bodies sliding in sand.** divesim.py drags a blunt body into a tray with the same solver (0.9 million grains, about 30 s). Slow the slide (0.45 s) or grains get pushed up the nose as a sheath. Then run slump.py: anything steeper than about 33 degrees slides until it can stand, with the volume kept. Use the true slope at each face; checking the two axes separately leaves straight terraces. The latest event wipes older prints under it (dive_near()).
- **Heaps** (sand round a half-buried robot): tip bucketloads on too steep, then slump.py.
- **Dark pits in rippled sand** are ripple troughs falling into hard shadow when a low sun shines nearly along the crests. Weaken the ripples near the tide line, where sand is damper and flatter anyway. Measure the share of the patch in shadow (relief2.py): 20% looked pitted.
- **Check the render, the mesh and the formula separately** (sandcheck.py) before changing anything: three guesses at the pits were wrong.
- **Clouds.** drift.py paints one sky per frame with the cloud decks slid along the beach wind and the sun left in place; render7.py takes them with skies=. Real drift is invisible in a 4 s shot, so it runs about 15 times faster.
- **Flags in Newton.** clothsim.py runs several flags in one SolverVBD model (33 x 21 points, 60 g/m2, 60 substeps a frame, 10 iterations; 6 flags, 4 s, 46 s of work). With few substeps the cloth stretched 3.6 %; with 60 the tower flag stretches 1.0 % and the 34 mm castle flags about 4 %. Too little bending stiffness, or eddies that are too strong, crumple small flags: scale the bending stiffness with (length / 155 mm) squared.
- **See-through cloth needs a fine mesh.** Light through a coarse flag shows every facet as red squares. Simulate coarse, then refine with a spline before drawing (props.py, windcloth.py).
- **Robots that walk on their own motors.** duckwarp.py and courtwalk.py run the trained walking policy in MuJoCo Warp, many ducks at once, each with the BAM servo model. 32 ducks for 8 s: none fell, on flat ground or on 8 mm sand ripples. Asked for .25 m/s they walk about .10, so ask for .45. Keep the height field cells at 2 cm: finer ones overflow the contact limit of 50 per geom. The sand is rigid to the feet in this step; Newton's sand solver makes the prints. duckanim.py puts a walk into the scene, after checking that every scene joint matches the simulated one.
- **Batch files.** `call` expands percent signs a second time, so a pattern such as `%%04d` arrives broken. render7.py takes `#` for the frame number instead.
- **Which solver does what.** Waves, spray and foam: own FLIP solver on NVIDIA Warp. Sand prints and slides: Newton implicit MPM. Flags: Newton VBD. Walking ducks: MuJoCo Warp. Palms, grass, blowing sand, ball flight: own small solvers on the one wind field. Picture: OpenUSD and RTX path tracing.
- **Net in Newton.** netsim.py ties 94 x 11 knots with stiff springs in SolverVBD (cords stretch at most 0.35 %) and drags each cord by the wind across it. The solver crashes (CUDA error 700) on a model with no triangles, so add one tiny pinned patch far away. clothanim.py moves the built net and flags: each vertex rides in the small frame of the cloth point under it, so thickness and shading normals stay right.
- **Volleyball by search.** rallysim.py: 1,024 copies of the hitter start from the same moment in MuJoCo Warp, on the walking policy, and try 11 choices each (step, head angles, neck and leg swing, timing). Keep the best 4 %, narrow, repeat 4 to 14 times; about 1.3 s a round on a free GPU. The best header becomes the next duck's incoming ball. Eight in a row cleared the net, each found from where the last ball really went. What mattered: stand 28 cm from the net, reward balls that cross high (it buys the partner time), and record the 20 steps between policy calls as one Warp graph (10 times faster).
- **A bouncy ball in MuJoCo.** Use negative solref: stiffness (pi / contact time) squared, damping from the share of speed kept. 8 ms contact at a 1 ms time step keeps about 80 %. Check with a plain drop first.
- **Not yet physical in the rally:** the ducks play on a flat floor at the height of the sand, and the ball does not touch the net or the visors.
- **A wave against the sandcastle.** castlesim.py puts water and wet sand in one Newton implicit MPM run (about 1 million grains, 5 mm voxels, 2 ms steps, 1.25 s in under 2 minutes). Water is the same material with friction, cohesion and tension at zero. Lessons: (1) keep `tensile_yield_ratio` at 0 for sand; it is a share of the crushing pressure, which is unlimited by default, so .3 glued the castle solid. (2) `pic` transfer makes water sluggish; `apic` with air_drag .05 splashes and stayed stable here. (3) Wetting: a grid counts water near each sand grain, soaked sand passes it on more slowly, and cohesion and friction fall with wetness (editing model.mpm arrays in place is enough). (4) Check first that the dry castle stands still. castleview.py draws the grains quickly for previews.
- **Search on bumpy sand.** In MuJoCo Warp, let only feet and ball touch a fine height field (own collision bit). Fallen bodies otherwise overflow the 50-contact limit and flood the log. A height field makes the search about 10 times slower than a flat floor.

### Castle wave in the finished scene, and floating things in simulated water

- `castlesim.py` makes the grains; `castlemesh.py` turns them into a smooth sand surface, a water surface and flying drops, and hides the built castle and moat. A 77-frame shot takes under 20 s in three parts at once. Lay the parts over the scene with `render7.py layers=a.usdc,b.usdc anim=a.usdc,b.usdc`; nothing in the scene file changes.
- Only drops that really fly become points. A thin film on the sand drawn as points looks like beads: leave out water within a grain or two of sand and anything below 12 mm.
- Split each drop into three smaller ones with a strong bias to tiny sizes. Equal drops look like foam balls.
- **Water that slowly sinks is a solver setting, not a leak.** With the default strain basis (`P0`) a still tank lost 14 mm of 129 in half a second. More iterations did not help. `strain_basis = 'pic8'` lost 2 mm and `integration_scheme = 'gimp'` lost 3. Always run a still tank first and compare the level.
- `ringsim.py`: the duck and swim ring as one floating body, pushed by the water and pushing back. Each step, take last step's push out of the body's speed before the water solver runs, then add the new push (the pattern in Newton's `example_mpm_twoway_coupling`). Check that in still water the lift equals the weight.
- Give a wave that enters a shot soft sides (`full=` in `castlesim.py`), or the water ends in a straight wall that the camera sees.
- Towels: `drapesim.py` with 6 to 9% more cloth than the towel's length gives 11 to 14 mm wrinkles; 3.5% lies flat. Merge the results into `tex/drape.npz`; `props.py` and `clothanim.py` use it when it is there.
- **Cutaway block of sea:** `ringmesh.py` stands the simulated tank on the beach on a white plinth and moves the real duck and its drink with the simulated ring. Pull the camera back until both ends of the block show. Lighter `absorb` lets the legs show through the side.
- **Solver's own view:** `grainview.py` draws only the grains with an empty side (about one in nine), coloured by speed. Render it from the same camera, then wipe between the two clips.
- Warp cannot compile kernels from code run with `exec`. Put shared kernels in a module (`surfaces.py`) and import it.
- **A search needs a slope to climb.** In the rally on bumpy sand every header that fell short of the net scored the same, so the search stalled. Score a miss by how far it missed.
- **"How it works" shots.** Render the same camera twice, finished and as the solver sees it, then `howto.py` wipes between them and adds a label. Water and sand: `grainview.py`. Cloth: `clothwire.py` (the 33 x 21 simulated points and threads). Robots: `jointview.py` (joints, turning axes, links, ball path; joints redden as they turn faster).
- **The scene's `/World` is lifted 8 m.** Anything placed under it from world positions must be multiplied by the inverse of `/World`'s own transform first. A layer added as a sublayer also has its times rescaled when its frame rate differs, so copy values frame by frame as `render7.py` does.
- **Lifeguard.** `guardsim.py`: the duck stands on its walking policy and only its head commands change (scan, snap to the surfer, two whistle bobs); 0 of 16 fell. `duckanim.py ducks=Lifeguard out=guard.usda` writes it and swings the binoculars and whistle as small damped pendulums driven by the body, stopped by the chest. A duck has no hands: let hanging things swing rather than float up to its eyes.
- **Lifeguard outfit.** `wear.guard()`: `Body_guard` red (.58, .010, .014) and `Acc_guard` white, red cap and shades, a cross on cap and chest laid on by casting rays from the front, a pea whistle on a cord, one ridged stripe of sun cream under each eye. The shades sit 3 mm higher than on the other ducks so the stripes show on the dark face; against a white beak they disappear. `guardlook.py` writes the outfit as a layer (`guardlook.usdc`) over the set, so a costume change takes seconds and not a full build. Give `duckanim.py` the same layer with `over=`. A chrome whistle reads as a medal: make it white.
- **Check a new prim path against the scene first.** The grain view was put at `/World/Grains`, which the set already uses for its loose sand. The layer's transform moved the set's instancer prototypes into view as one solid box, and it looked like a fault in how RTX draws points. Listing every prim under the path with its bounds found it in one run (`findbox.py`).
- **Palm trunks bend.** `windsway.py` treats each trunk as a tapered bending beam (14 finite elements, 1.6 kg crown, wind drag at the top, first swing at .70 Hz) driven by the shared gusts. The crown travels about 16 cm on a 2.2 to 2.6 m palm and carries the fronds, husk and coconuts. Subtract the steady lean, since the still pose already leans. The leaflets on a frond are still rigid: fronds are shared instances.
- Put `wind.usda` in `anim=` for every clip that shows palms, grass or towels, or they stand still.
- **Short straw.** The lounging duck's straw used to reach the beak, which meant a loop round the face. `drink()` without `straw=` leans a short one on the rim. A prop that only makes sense when touched should be left at rest, not stretched to reach. `drinklook.py` lays the change over the set until the next build.
- **A robot riding a simulated wave.** `surfsim.py`: the stored FLIP sea gives height, slope and current at any time and place; 45 panels under the board turn that into buoyancy, planing lift, skin drag and fin force on a free MuJoCo Warp body, and the duck stands on it by friction only. What made it work, in order: start at the wave's own speed (3.3 m/s) angled across the face; let the bottom push but not suck; let the search choose the stance, since a deck tilted 25 degrees needs the uphill leg bent; add a balance reflex (tilt and turning speed into ankles, hips and knee difference) whose strengths the same search tunes. Planned moves without a reflex always fell within half a second, however many tries.
- **Blend a simulated patch into the set.** A box of simulated water ends in a wall. `castlemesh.py` sinks the surface below the sand towards the rim along a wandering line (10 cm ramp, 6 cm wander), then recomputes normals. From the drone view the square is gone.
- **Prints that form and wash away.** `washsim.py` drives two webbed-foot colliders with a recorded walk through a tray of sand grains, then starts a second run from those grains with a sheet of water on top that soaks and flattens them. `washmesh.py` lays the result on the beach, `washduck.py` puts the walker on its own prints.
- **Ball into the net.** `netsim.py ball=1`: the ball and the cords push each other inside the cloth solver's step. A 1.1 g ball at 2.6 m/s moves the cords 12 mm.
- **On Windows, ending a scheduled task does not end its Python.** Find it by command line and stop it by process number, or it keeps the GPU busy.

## Added Dec 21: natural sunset light, water over prints, mist, dives, searching for rallies

### Light: keep the sunset loud without turning the sand red
- With the sun near the horizon, flat sand is lit mostly by the **sky**, not the sun. A sky painted pink all the way up turns sand red and shadows purple.
- Measure it before rendering: sum the sky's light on an upward surface and compare green to red. The bad sky gave 0.28, the good one 0.81. A quick script beats guessing from renders.
- Paint three zones. Round the sun: gold, coral, pink, as loud as you like. Overhead, where no camera looks: evening blue. Away from the sun: peach and rose on the horizon, rising to pale blue, about as bright as the lit ground. Dark violet behind sunlit dunes looks wrong.
- Sun lamp at 7 degrees: (1, .74, .50). (1, .58, .34) was too orange.
- Put light, and any fix to a prop, in a layer that the **main scene** loads. A fix kept in a side layer only shows in the shot that names it. Check every renderer that builds its own layer list.

### Water that runs over footprints (`swashsim.py`, `swashmesh.py`)
- Grain or 2 cm water solvers make a thick, jelly-like edge at this size. Use the shallow-water equations on the real beach height at 3 mm: HLL fluxes, hydrostatic reconstruction for the wet and dry line, bed friction, a little soaking in. 4.2 s takes about 11 s on one GPU.
- Send the wave in as an incoming characteristic at the sea side, uneven along the shore.
- Prints fade by moving sand down the slope of the bed wherever the water is fast (Exner). Print relief went from 1.33 to 0.70 mm in one wave.
- Carry foam and texture coordinates with the flow. Blend into the still sea over 30 cm or more, or the seam shows as a green strip.

### Mist off a breaking wave (`mistsim.py`)
- Take the lip from the wave surface, throw more from high and broken stretches, then let drag, settling, eddies and the one beach wind carry the drops. Total drop area sets how thick it looks: about 0.75 m2 along 17 m reads as light spray at 0.6 mm drops.

### Robots
- Dive (`divesim.py`): run in on the walking policy, then search the timing and joint pushes for the dive.
- Rally on bumpy sand (`rallysim.py`): the best single hit is often a dead end. Keep several different good hits per ball, prefer high ones that give the next player time, and back up when nobody can answer. A height-field floor is roughly 30 times slower to search than a flat one.
- Real string hardly stretches. Print the largest cord stretch and reject a net run over about 2 %.
- Check floating bodies against Archimedes, and take the weight from the robot model. The first swim ring run used 0.50 kg for a robot that weighs 0.74 kg.

### Running jobs on Windows
- Register one-off tasks with a start time already past (`/ST 00:00`), then run them by hand. With a time later in the day they all fire then.
- One path-traced render at a time per 32 GB card, unless you have measured that two fit.
- Write files another job reads under a temporary name, then rename.
