# Text to 3D props: an experiment

**Outcome: fully generated props were not as good as our original technique. A generated body with hand-built
tack worked pretty well.** That mix is the part worth using again, for carved or organic shapes. The props in the
[Christmas sleigh scene](../../programs/isaac-workshop/christmas-sleigh/) are modeled by hand in code and
Blender, and that stays our main way to make them. Nothing in this folder is used in that scene, its film or its games.

We wanted to know if typing an idea could give us props as good as the snowman and the sled. We built a small
web page for it, the Prop Maker, and tested one hard case, a rocking horse, in 4K beside the hand-built props.
The fully generated horse still looked weaker after a polish pass. Generating only the body, then building the
saddle, straps and rockers by hand in code, held up much better. This folder keeps the code and what we learned.

No model weights, textures, generated models, rendered frames or private addresses are in this folder.

## How a prop is made

| Step | What does it | Time on a DGX Spark |
|---|---|---|
| 1. Idea to picture | Qwen-Image 2512, 30 steps, plain gray background | about 2 minutes each |
| 2. Cut out the object | BiRefNet | part of step 3 |
| 3. Picture to 3D | Pixal3D, with the TRELLIS.2 shape and texture decoders, DINOv3 features and MoGe-2 for the camera angle | 3.5 to 5 minutes for most props, 12 for the most complex |
| 4. Rebuild the surface, unwrap it, bake color, roughness, normals and shading | ComfyUI's own mesh nodes | part of step 3 |
| 5. Finish the files | `prop-maker/export.py` | under half a minute |

The result is one full model (about 200,000 triangles, 4096 px textures), one light model (about
50,000 triangles), a USD folder and a USDZ. The USD is in metres, Z up, standing on the origin, with a
`UsdPreviewSurface` material.

## What is here

| Path | What it is |
|---|---|
| `fetch_models.sh` | Downloads the exact model files from Hugging Face and checks their SHA-256 |
| `serve.sh` | Runs a private ComfyUI that stops itself if memory gets low |
| `concepts.py` | Paints concept pictures for a list of props |
| `prop-maker/gen3d.py` | One picture to a textured GLB through ComfyUI. `--high` is for close-ups |
| `prop-maker/export.py` | GLB to finished GLB, USD and USDZ, then runs the OpenUSD validators |
| `prop-maker/server.py`, `static/` | The Prop Maker web page |
| `horse/` | The two ways we tried to bring the rocking horse up to the scene's standard |
| `scene/` | Layers, cameras and a small patch for rendering the horse in the sleigh scene without changing it |

## Set it up

Tested on a DGX Spark with ComfyUI at commit `eb460bba69298a2764a8af17d88e9e1bac9f65a0`. No custom
nodes are used. The models take about 40 GB of disk.

```bash
./fetch_models.sh ~/ComfyUI/models
```

`serve.sh` and the page expect ComfyUI's Python at `../venv/bin/python` next to the ComfyUI folder. Set
`COMFYUI_PYTHON` if yours is elsewhere.

**From the command line.** Run these from an empty working folder, with `T` set to this folder:

```bash
COMFYUI_DIR=~/ComfyUI $T/serve.sh &
python3 $T/concepts.py                     # pictures land in out/concept/
COMFY_URL=http://127.0.0.1:8199 python3 $T/prop-maker/gen3d.py --model pixal3d --image out/concept/owl_00001_.png \
    --seed 777 --tex 4096 --faces-hi 200000 --out runs/owl
python3 $T/prop-maker/export.py runs/owl/*_hi_*.glb runs/owl/*_lo_*.glb owl '{"name":"Owl","metal":false,"height_cm":30}'
kill $(cat server.pid)
```

**The page.** Copy `prop-maker/` to `~/prop-maker`, then:

```bash
cd ~/prop-maker && python3 -m venv venv && venv/bin/pip install -r requirements.txt
curl -L -o static/model-viewer.min.js https://cdn.jsdelivr.net/npm/@google/model-viewer@4.0.0/dist/model-viewer.min.js
echo you@example.com > owner && chmod 600 owner      # the Tailscale login that may use it
cp prop-maker.service ~/.config/systemd/user/ && systemctl --user enable --now prop-maker
sudo tailscale serve --bg --https=9458 unix:$HOME/prop-maker/http.sock
```

- It listens only on a Unix socket and accepts one login, taken from the header that Tailscale Serve
  adds. Do not put it behind a proxy that passes that header through from visitors.
- One job runs at a time. ComfyUI starts when there is work, needs 30 GB of free memory to start, and stops
  after 10 idle minutes or if free memory drops below 8 GB. That keeps other services on the machine safe.
- Finished files are copied to the folder in `PROP_MAKER_NAS`, which must be a mounted SMB (`cifs`)
  share. Each copy is checked by SHA-256 before the local one is dropped. If the share is away, the files wait.
- Remove moves a prop to `_removed`. It never deletes.

## Trying to match the hand-built props

A prop straight from the generator looks fine in the background and weak beside the sled in a 4K
close-up. We tried two fixes on the rocking horse.

**1. Polish the generated model: not good enough** (`horse/polish.py`). Repaint the red to the sleigh's red, make only
the gold trim metal, close paint specks, add wood grain and a clear coat, and lift real snow off the
up-facing parts. Start from a `--high` build at `--res 1536 --faces-hi 1000000 --tex 8192`: 996,940
triangles and 24 minutes.

**2. Mix: worked pretty well** (`horse/` apart from `polish.py`). Generate only the part that is hard to model by hand, the
carved body, from a picture of a plain horse with no tack. Build the saddle, straps, bridle, reins and
rockers in code, fitted to that body. The hard edges are then truly sharp and every piece has its own material.

| Order | File | What it does |
|---|---|---|
| 1 | `bare.py` | Three pictures of a plain horse. Build the best with `gen3d.py --high`, then `export.py` at 60 cm |
| 2 | `prep.py` | Turns the body straight using its own left-right symmetry, sorts it into body, hair and hooves, and repairs the leg the picture hid |
| 3 | `measure.py` | Draws the body on a 10 cm grid, to read off the few positions in `land.json` |
| 4 | `horse.py`, with `tack.py` | Wraps straps round slices of the body, drapes the saddle and builds the rockers: 95 parts, 199,858 quads |
| 5 | `author.py` | Writes the USD with Omniverse and preview materials |
| 6 | `paint.py` | Paints 8K body textures: plain colors, darker in the carving, wood grain on top |

```bash
cd horse && gcc -O3 -march=native -fopenmp -shared -fPIC grain.c -o grain.so -lm
B=path/to/usd; O=path/to/hybrid               # B holds Bare_horse.usd and textures/
python prep.py $B/Bare_horse.usd $B/textures/Bare_horse_ $O/bare.npz
python horse.py $O/bare.npz $O/parts.npz land.json
python author.py $O/bare.npz $O/parts.npz $O tex
python paint.py $O/bare.npz $B/textures/Bare_horse_ $O 8192
```

These need the packages in `prop-maker/requirements.txt`, and Poly Haven's `wood_table` color and OpenGL
normal maps (CC0) saved as `wood_dif.jpg` and `wood_nor.jpg`. Several numbers in `prep.py` and `land.json`
belong to our particular horse. For another body, read new ones off `measure.py`; the strap, drape and tube
builders in `tack.py` work on any shape.

**In the scene.** Copy `scene/` into `XMAS_ROOT`, with the horse in `hybrid\` or `horse\` beside it. The
layer sits on top of `scene.usdc`, so the original is untouched. The scene's own `shots.py` has no `scene=` or
`sharp=1` option, so apply `scene/shots-options.patch` to a copy of it first. This renders the three 4K cameras:

```text
python shots.py out=out\horse scene=scene_hybrid.usda views=views_horse.json only=horse-tight,horse-close,horse-wide sharp=1 w=3840 h=2160 spp=128
```

## What we learned

- **Blurry close-ups were the renderer, not the model.** Omniverse streams textures and kept low-resolution
  copies. `sharp=1` in the patch turns streaming off, on the command line and again before the stage opens.
  It uses more GPU memory.
- **The generator cannot see what the picture hides.** Our horse came back with the lower half of one hind leg
  missing. Always look at the far side. `prep.py` mirrors the good leg and blends the join.
- **Fur and cloth can come back marked as metal**, and then look almost black. The exporter turns metal off
  unless you say the prop has shiny metal parts.
- **Glass comes back as solid white panels.** Replace it by hand.
- **Models can lean.** The exporter sets the widest base on the floor, but only for small tilts, because a rocking
  horse really does rest on a curve.
- **Painted color carries baked mistakes.** Automatic recoloring put gold on the legs and red in a nostril until
  the masks were limited to patches next to real straps.
- **More triangles alone did not fix it.** Small straps and buckles stay soft at a million triangles. Building
  them in code did fix that.
- **One picture, one object.** A three-quarter view on plain gray with space around it works best.
- **Watch shared memory.** On the Spark the lowest free memory was 29 GB for a normal build and 13.8 GB for the
  largest one, beside a language model. On the render machine, two 4K renders at once ran out of GPU
  memory, so check that nothing else is rendering.
- **Pick the method by the part.** Hand-build anything with straight edges, straps or repeated parts. Generate the
  carved or organic body that is hard to model, then fit hand-built parts to it. Use fully generated props for
  quick ideas, not for finished scenes.

Known gap: the mixed horse's eyes look flat up close.

## Validation

- The owl, horse and lantern files passed the OpenUSD validators and Apple's `usdchecker`. The horse
  rendered in Isaac Sim 6.0.1.
- This public copy was run from a clean folder. `gen3d.py` sends ComfyUI the same instructions as the two
  scripts we used. The page starts, and refuses a visitor without the right login. The mixed horse rebuilt
  with identical geometry, and its textures matched in all but 0.001% of pixels.
- `shots-options.patch` was carried over from our own copy of `shots.py`. It has not been rendered from this
  version. The 10-minute idle stop has not been tested on its own.
- There are no automated tests.

## Credits and licenses

The code here uses this repository's license. The models are downloaded from their own publishers and keep their
own terms; read them before you use the results, and note that downloading the DINOv3 file means accepting
Meta's DINOv3 license. The models are Qwen-Image 2512, Pixal3D, TRELLIS.2, DINOv3, MoGe-2 and BiRefNet,
in ComfyUI's repackaged files. The page uses Google's model-viewer.
