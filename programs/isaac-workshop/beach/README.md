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
| 2. Draw the textures and the sky | `textures.py` | Python with NumPy, Pillow | `tex/` |
| 3. Build the sand, props, land ducks and lights | `build.py set` (`kit.py`, `props.py`) | Isaac Sim's bundled USD | `set.usdc` |
| 4. Build the sea at one moment, wet sand, sea ducks | `build.py water` (`sea.py`) | the same | `water.usdc`, `scene.usda` |
| 5. Path trace the stills | `render.py` | Isaac Sim 6.0.1 | PNG |

`shore.py` holds the shape of the sea floor, which the simulation and the scene share. `layout.json`
places the props and ducks. `views.json` holds the cameras. Units are metres, Z is up, and the whole
set is lifted 8 m because the renderer tints what lies below zero.

### The water

- **The breaker is simulated.** `wave.py` is a 3D FLIP solver: particles carry the water, a grid keeps it
  incompressible, and the surface has a ghost-fluid pressure boundary. A paddle at the sea end makes a
  small wave and then a 0.60 m one. They steepen over a sand bar, the second one throws a lip and
  closes a tube, and the first one is running up the sand at that moment.
- **So is the white water.** Where water traps air or moves fast, the solver sheds spray, foam and bubbles as a
  second set of particles. Spray and thick froth are drawn as points. Foam is a pattern on the surface
  whose cover follows those particles.
- **The open sea** is an FFT ocean with a JONSWAP wind spectrum. It is laid over the simulated strip offshore,
  so there is no visible join.
- **Light in the water.** The surface refracts (index 1.333) and the water absorbs red first, so it goes from
  clear to green-blue with depth. `sea.py` traces sunlight down through the surface and paints the bright
  caustic lines on the sand. Sand darkens where a wave has been, and the freshly wet band has a film of water that mirrors.

### What is staged

- The ducks, the surfboard and the swim ring are placed by hand. They do not push the water, and the water does not move them.
- The spray behind the surfboard is made by a formula, not by the solver.
- The simulated strip is 8 m wide and repeats along the shore, so the same wave peaks come back further
  away. Rocky headlands hide the ends.
- A little light is scattered by hand inside the water (`milk` in `beach.mdl`) in place of real volume
  scattering, so that a wave with the sun behind it glows.
- The front edge of the swash is always given foam. Without it the 2 cm grid shows as glassy blocks.

## Set it up

The scripts use Windows paths and were run on Windows with an RTX 5090.

| Variable | Meaning |
|---|---|
| `BEACH_ROOT` | Working folder. Copy the scripts into it. |
| `BEACH_ISAAC_CACHE` | `<Isaac Sim venv>\Lib\site-packages\isaacsim\extscache` |
| `BEACH_DUCK_USD` | Your MicroDuck USD with named links, such as the one the attic scene uses |
| `SUN_AZ`, `SUN_EL` | Optional sun direction in degrees. Set the same values for `textures.py` and `build.py`. |

```text
python wave.py out=sim\hi dx=.02 T=8.15 save=7.2 fps=10 diffuse=9e6 rate=150 mesh=1.34      the waves; frame 76 is the one in the stills
python textures.py
python build.py set water sim=sim\hi f=76
python render.py out=out\test w=960 h=540 spp=48 iso=55                        a small frame from every camera
python render.py out=out\4k w=3840 h=2160 spp=1024 iso=55 blend=.03
```

| View | Shot |
|---|---|
| `wide` | The whole beach into the sun |
| `curl` | The surfer in front of the tube |
| `castle` | The sandcastle, shallow focus |
| `swash` | Reflections in the wet sand, the wader and the floating duck |
| `chair` | The duck in the deck chair |
| `land` | Looking back at the beach from the water |

On an RTX 5090 the simulation takes about 5 minutes, and each 4K still at 1024 samples takes 70 to 107 seconds.

## Credits

White water follows Ihmsen et al., *Unified spray, foam and air bubbles for particle-based fluids* (2012).
The paddle follows Goring (1978). The open sea follows Tessendorf, *Simulating Ocean Water*. The surface
comes from Zhu and Bridson, *Animating Sand as a Fluid* (2005). Several USD builders started in the
[Christmas sleigh run](../christmas-sleigh/README.md).
