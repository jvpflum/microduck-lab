# MicroDucks at the beach

A path-traced Omniverse scene: seven MicroDucks on a beach at golden hour, with a breaking wave from
a real fluid simulation. One surfs the wave, two build a sandcastle, one balances a beach ball, one
wades in a snorkel mask, one floats in a swim ring and one lies in a deck chair under an umbrella.

It is a showcase made of stills. It is **not** a locomotion result: the ducks are posed by hand.

Everything in the set is built by the code here, including the sky. Nothing here downloads or ships the
robot model, NVIDIA assets, simulation output or rendered frames. Supply the robot model yourself.

## How it works

| Step | File | Runs in | Output |
|---|---|---|---|
| 1. Simulate the waves | `wave.py` | Python with NVIDIA Warp 1.13, on the GPU | `sim/hi/f_####.npz` |
| 1b. Look at slices of the result | `look.py` | Python with Pillow | preview PNGs |
| 2. Draw the textures and the sky | `textures2.py` (runs `textures.py` first) | Python with NumPy, Pillow | `tex/` |
| 2b. Check what the ducks wear, up close | `fit.py` | Isaac Sim's bundled USD | `fit.usda`, `fitviews.json` |
| 3. Build the sand, props, land ducks and lights | `build.py set` (`kit.py`, `props.py`, `wear.py`) | the same | `set.usdc` |
| 4. Build the sea at one moment, wet sand, sea ducks | `build.py water` (`sea.py`) | the same, with Warp | `water.usdc`, `scene.usda` |
| 5. Path trace the stills | `render.py` | Isaac Sim 6.0.1 | PNG |

`shore.py` holds the shape of the sea floor, which the simulation and the scene share. `layout.json`
places the props and ducks. `views.json` holds the cameras. Units are metres, Z is up, and the whole
set is lifted 8 m because the renderer tints what lies below zero.

### The water

- **The breaker is simulated.** `wave.py` is a 3D FLIP solver: particles carry the water, a grid keeps it
  incompressible, and the surface has a ghost-fluid pressure boundary. A paddle at the sea end makes small
  waves and then a 0.60 m one. The paddle and the sand bar change along the 24 m strip, so the wave is taller
  and earlier in some places: it peaks, throws a lip and peels away from three points instead of falling as one wall.
- **So is the white water.** Where water traps air or moves fast, the solver sheds spray, foam and bubbles as a
  second set of particles. The thick part is gathered into a billowed body of foam, the thin part becomes lace on
  the surface with small bubbles on it, and spray is drawn as short streaks along each drop's velocity.
- **Foam moves with the water.** `sea.py` follows the surface back through the saved frames, so the lace is
  stretched and torn the way the flow went.
- **The run-up** is a height field with a rounded front, because the last few millimetres of water are thinner
  than the solver's 2.2 cm cells. Thin water carries small ripples that run every way and is very slightly rough, so
  reflections wobble instead of smearing. The bubbles on it sit in the surface. Bubbles that float above a flat mirror
  each draw a long vertical reflection, and together those looked like icicles.
- **The open sea** is an FFT ocean with a JONSWAP wind spectrum: swell to the horizon, chop and fine ripples.
- **Light in the water.** The surface refracts (index 1.333) and the water absorbs and scatters light inside, so a thin lip
  glows turquoise and thick water goes deep green. `sea.py` traces sunlight down through the surface and paints the
  bright caustic lines on the sand.

### The sand and rocks

Displaced sand with wind ripples, dunes, webbed three-toed prints along the path each duck walked, and a tide line
with weed, shells and pebbles. Sand goes from dry to damp to mirror-wet towards the water.

Three values on the sand mesh control the wet look: `wet` darkens it, `gloss` says how whole the film of water is, from a soft
mirror at the water's edge to matte at the tide line, and `pud` marks standing water in prints and hollows. Where the film is
whole it lies smoothly over grains and small ridges. Sand under water gets no film of its own, or it would reflect twice.
Thin threads of water run back to the sea.

The sandcastle stands in a moat of slightly cloudy sea water on levelled ground, with a channel dug towards the sea. Its lower
part is damp, dark sand with slumped edges and drips, and it dries towards the top (`Castle` in `beach.mdl`).
 The rocks are layered, with a dark wet foot.

### What the ducks wear

`wear.py` measures the robot's own shells with rays and fits each item to them: hat crowns close around the head, glasses
rest on the face with their arms along the sides, the mask strap goes round the head, and leis and swim rings follow the body.
The deck chair's cloth sags around the points of the duck that sits in it.

### What is staged

- The ducks, the surfboard and the swim rings are placed by hand. They do not push the water, and the water does not move them.
- The spray behind the surfboard is made by a formula, not by the solver.
- The simulated strip is 24 m wide and repeats along the shore. Rocky headlands hide the ends.
- The water absorbs and scatters more strongly than real sea water, because the whole scene is duck sized. A little
  extra light is also let through by hand (`milk` in `beach.mdl`).
- Foam cover is raised by hand where the wave has broken, and the front edge of the run-up is always given foam.
- The moat, the puddles and the threads of water are modelled and do not flow. The caustic light under the thin run-up is
  exaggerated, and damp sand reflects less than it would in life, so that the low sun does not bleach it.
- For the view `land`, the breaker behind the camera does not cast its long shadow on the beach.

## Set it up

The scripts use Windows paths and were run on Windows with an RTX 5090.

| Variable | Meaning |
|---|---|
| `BEACH_ROOT` | Working folder. Copy the scripts into it. |
| `BEACH_ISAAC_CACHE` | `<Isaac Sim venv>\Lib\site-packages\isaacsim\extscache` |
| `BEACH_DUCK_USD` | Your MicroDuck USD with named links, such as the one the attic scene uses |
| `SUN_AZ`, `SUN_EL` | Optional sun direction in degrees. Set the same values for `textures.py` and `build.py`. |

```text
python wave.py out=sim\hi dx=.022 T=9.35 save=7.9 fps=10 diffuse=2.4e7 rate=150 mesh=1.34      the waves; frame 88 is the one in the stills
python textures2.py
python build.py set
python build.py water sim=sim\hi f=88
python render.py out=out\test w=960 h=540 spp=48 iso=58                        a small frame from every camera
python render.py out=out\4k w=3840 h=2160 spp=1024 iso=58 blend=.03
```

`render.py` can try a water setting without a rebuild, for example `"mat=absorb:8,1.1,.75;milk:.09"`. Keep the number
of drawn points (`bubbles=`, `mist=`) under about 8 million in all: with 11 million the renderer ran out of resource descriptors and hung.

| View | Shot |
|---|---|
| `wide` | The whole beach into the sun |
| `curl` | The surfer in front of the tube |
| `castle` | The sandcastle, shallow focus |
| `swash` | Reflections in the wet sand, the wader and the floating duck |
| `chair` | The duck in the deck chair |
| `land` | Looking back at the beach from the water |
| `surfer` | The surfer up close |
| `lounge` | The deck chair from the side |
| `snorkel` | The wader up close |
| `moat` | Low over the moat, with the castle in the water |

On an RTX 5090 the simulation takes about 18 minutes, building the sea about 5, and each 4K still at 1024 samples takes 84 to 118 seconds.

## What the review rounds changed

The stills went through three rounds. Each fix below came from looking at a 4K frame up close.

| Round | What looked wrong | What fixed it |
|---|---|---|
| 1 to 2 | The breaker was one straight wall, and the 8 m strip repeated the same peaks | A 24 m strip with three peaks that peel, and open sea out to the horizon |
| 1 to 2 | The wave face looked oily and marbled | Fine chop and ripples at true scale, stretched along the direction of travel |
| 1 to 2 | Foam read as white beads or a flat lace sheet | Foam carried along by the flow, thick white water where the wave broke, finer spray |
| 1 to 2 | Hats, glasses and the lei floated off the ducks, and swim rings went through their legs | `wear.py` measures each shell with rays and seats every item on it |
| 1 to 2 | The chair duck hung in front of the sling with its feet through the rail | The sling sags under the duck, its legs go over the rail and its heels rest on the sand |
| 1 to 2 | The sand was too orange, with a grid of oval footprints | Paler sand, wind ripples, dunes, webbed prints along paths, and a tide line |
| 2 to 3 | Reflections in the run-up were smeared into vertical streaks | Foam bubbles had floated just above a perfect mirror, and the sand under the water reflected a second time. Both were removed |
| 2 to 3 | Wet sand was either a mirror or a glare patch | Roughness rises as the sand dries away from the water, with puddles and trickles |
| 2 to 3 | The castle stood on dry sand | A moat of sea water that reflects it, with a damp, slumped base |

Still rough after round 3: a small white sun patch on the sand to the right of the castle, a plain puddle at the
front of `swash`, and a thin top flag in `moat`. Only `moat`, `castle`, `swash`, `wide` and `land` were rendered
again in round 3.

## Credits

White water follows Ihmsen et al., *Unified spray, foam and air bubbles for particle-based fluids* (2012).
The paddle follows Goring (1978). The open sea follows Tessendorf, *Simulating Ocean Water*. The surface
comes from Zhu and Bridson, *Animating Sand as a Fluid* (2005). Several USD builders started in the
[Christmas sleigh run](../christmas-sleigh/README.md).

## v4 and v5: film, snacks and the look rework

**How the look is made, with every value an agent needs to repeat it in Omniverse or Blender, is in [../LOOK_GUIDE.md](../LOOK_GUIDE.md).**

| Step | File | Output |
|---|---|---|
| Grain textures at true scale (0.1 to 0.4 mm grains, glints, coarse ripple troughs) | `textures5.py` | `tex/sand5*`, `tex/castle5*` |
| Bottle labels and ice-pop wrappers | `textures5b.py` (uses `textures3.py`) | `tex/label_*`, `tex/pop_wrap*` |
| Cooler, bottles, ice pops, snacks | `snacks.py` | part of `set.usdc` |
| Film: per-frame water, ducks and camera | `film.py pre`, `film.py static still=<sim frame>`, `motion.py`, `film.py water` | `film/` |
| Render the film, resumable, yields to games | `filmrender.py`, driven by `gofilm.py` | `out/<film>/` |
| Motion blur, surf sound, x264 | `cut.py` | the master |

- `run.bat.example` shows the environment the scripts expect, including the sand bar chosen for v5
  (`BARX=-2.4`, `BAR=.24`, `BARV=.08`, tongues at y = -9.3, 1.8 and 7.5 m). With it the wave plunges into a barrel
  over the tongues and spills between them, peeling along the shore at about 4 m/s.
- v5 changes: one-piece spade and bucket handles; a trowelled sandcastle with carved windows, arrow slits, a stair round the keep,
  square merlons, crumbs and broken bits; grain-scale sand with glints and crumbly print rims; white water as two scattering
  volumes (see-through edges, dense core) with wind-feathered spray; foam streaks on the wave face; swell sets offshore;
  glass bottles with liquid, labels, caps and dew; ice pops with bites, drips and wrappers; a bent coconut straw that is checked
  to clear the head by at least 1 mm.
- The new MDL materials `IcePop`, `BottleGlass`, `Soda` and `WhiteWater` are in `beach.mdl`.
