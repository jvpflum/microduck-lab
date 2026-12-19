# Microduck Sleigh Run

A browser game made from the Christmas sleigh scene. Five MicroDucks pull a Santa duck through
the snow at night. You make three trips and collect twelve presents on each. It uses Three.js,
plain JavaScript and no build step. It is a toy, **not** a locomotion result.

## What is in this folder

| File | What it does |
|---|---|
| `relink_scene.py` | Points a copy of the scene's USD file at local files |
| `export_glb.py` | Turns that USD into the web model, the walk loops and the textures |
| `web/index.html`, `web/game.js`, `web/sound.js` | The page, the game and the sound |
| `build-site.py` | Makes a self-hosted copy with Three.js and the fonts included |
| `tests/` | Plays and checks the game in a real browser |

**Not in the public repository:** the converted model (`web/scene.json`), the walk loops
(`web/gait.json`) and the pictures (`web/*.jpg`). They hold the robot model, a personal name, two
family dogs and a rack photo. The game does not start without them. Make your own with the steps below.

## Build it

1. Build the [Christmas scene](https://github.com/jvpflum/microduck-lab/tree/main/programs/isaac-workshop/christmas-sleigh) first.
2. Make an empty work folder with a `src/` folder inside. Copy these in from the scene's working folder:
   `scene.usdc`, `rig.json`, `sim/final.npz` (as `final.npz`), `props/`, `tex/`, `dogs/`, the textures
   from `assets/ph/` (as `ph/`) and your MicroDuck USD (as `duck.usd`).
3. Install the Python packages: `pip install usd-core numpy scipy pillow fast-simplification`.
4. In the work folder, run `XMAS_ROOT=<folder the scene was built in> python <this folder>/relink_scene.py`.
5. In this folder, run `python export_glb.py <work folder> web`.
6. Serve `web/` with any local web server, such as `python3 -m http.server -d web`, and open it.

To host it without outside sites: `npm install three@0.170.0` in any folder, then
`python3 build-site.py <that folder> <new output folder>`.

## How it was made

**From film scene to web model.** The film file is about 89 MB of USD, with some parts far too heavy for
a browser. The exporter reads it with Pixar's USD library and groups meshes by moving part and material. It
then simplifies each one to a triangle budget and writes a glTF file by hand. The result is 6.2 MB.
It was all done on a copy, so the 4K render could keep running.

**The walk is real.** The ducks in the film were simulated in MuJoCo with the Arena walking policy. The
exporter finds the cleanest repeating step of each duck in that recording and saves it as a loop. The
game plays those loops back at a rate matched to the sleigh's speed. It does not run physics for the ducks.

**The sleigh follows a trail.** You steer only the lead duck. The game stores its path, including height,
and places the other ducks and the sleigh at fixed distances back along it. That gives smooth turns and
makes the whole team take a jump one after another.

**The forest is made in code.** The trail, snow, trees, lights, arches, gumdrops and ramps come from
`game.js`. Trees are drawn with instancing. NVIDIA's trees and lanterns are not used.

**The sound is made in code too.** Bells, quacks, barks and the train whistle are synthesised in the
browser. The tune is the "Jingle Bells" chorus (James Pierpont, 1857, public domain).

## How it plays

- **Trips:** trip 2 adds rolling snowballs. Trip 3 adds more of them and a storm.
- **Points:** each scoring move feeds a combo from x1 to x5. A crash or seven quiet seconds ends it. Each
  present and trick pays once per trip, so circling one spot earns nothing.
- **Pickups:** stars refill the dash, a red orb is a magnet, and a blue orb is a shield.
- **Secrets:** there are eight Easter eggs. Scores and secrets are saved in the player's browser.

To tune it, look for these names in `game.js`: `SPOT` (presents), `RAMPS`, `BALLS`, `WALK` (penguins),
`STARS`, `POWER`, `RANK` and `SECRETS`.

## Things worth knowing

- Keep every required item between the gumdrops. The first version put some presents off the track, and it
  felt unfair. `ON_TRACK` is the limit; the gumdrops are at `HALF`. Only secrets go in the trees.
- Robot CAD parts are full of holes and stall the simplifier. Merging close points first took one duck
  from 150,000 triangles to 26,600.
- Some sculpted meshes are wound inside out and look broken in a browser. The exporter compares each mesh
  with its stored normals and flips it when they disagree.
- A mesh can carry several materials through USD subsets. Ignore them and the candy canes lose their stripes.
- Do not simplify lettering, and lift it slightly off the panel behind it.
- Film fur is made of curves, which do not export. Small lumpy balls stand in for it.
- Some page hosts refuse `.glb`, so the model ships as JSON with the data in base64. The page puts it
  back together.
- Trees got between the camera and the sleigh. They now fade out along that line of sight.
- A dropped present first landed behind the player and cost a whole lap. It now lands just ahead.
- An arrow lying flat is invisible from behind. Tilt it toward the camera.

## Test it

```text
npm install playwright-core
node tests/play.mjs                   an autopilot plays a full game; checks controls, secrets and phone layout
node tests/perf.mjs                   frame rate; run it alone
node tests/ipad.mjs <folder or URL>   starts the game in WebKit with iPad settings
```

`play.mjs` and `perf.mjs` use the installed Google Chrome. `ipad.mjs` uses Playwright's WebKit; set `WK` to
its program path if Playwright does not find it. The last autopilot run finished all three trips in
1:58 with one crash and 38,830 points. An Apple M3 Pro laptop held about 59 frames a second at 1512 x 860
on a Retina screen. The simulated iPad started the game. A real iPad or phone has not been tested.
