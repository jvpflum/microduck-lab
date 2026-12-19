# MicroDuck Sleigh Run: the Unreal game

A small Windows driving game made from the [Christmas sleigh scene](../christmas-sleigh/README.md).
You drive Santa's sleigh, pulled by five MicroDucks, three laps around a snowy forest track and catch
presents on the way. It uses Unreal Engine 5.8 with hardware ray tracing and NVIDIA DLSS. It is a
holiday showcase, **not** a locomotion result: the ducks replay a recorded walk and nothing here runs a policy.

This folder holds the source only. It has no models, textures, sounds, DLSS plug-in, packaged game or
screenshots. You need the finished scene from the folder next door, with its own assets, to rebuild it.

## Play

| Action | Keyboard | Controller |
|---|---|---|
| Start, or race again | Enter | A |
| Go | W or Up | Right trigger |
| Brake | S | |
| Steer | A and D | Left stick |
| Boost, while the cheer bar lasts | Space or Shift | A |
| Quack | Q | |
| Restart | R | Y |
| Title screen, then quit | Esc | |

`M` turns the music off, `F1` steps through the DLSS modes, `F2` turns ray tracing on and off and `F3`
shows the frame rate. Each lap has 40 presents. Catching them fills the cheer bar. Deep snow at the edge
of the track slows the sleigh down.

## How it is built

| Step | File | Runs in | Output |
|---|---|---|---|
| 1. Point the copied scene at local files | `remap.py` | Python with `usd-core` | `Source-art/scene_local.usdc` |
| 2. Turn the scene into game models | `extract.py` (writes files with `glb.py`) | Python with `usd-core`, NumPy | one GLB per prop, duck link and tree part, plus `mats.json`, `rig.json`, `trees.json`, `motion.npz` |
| 3. Make the track, terrain, layout, walk cycle, snow and sound | `world.py`, with `mix.py` from the scene folder beside it | the same Python | more GLBs, WAVs and `Game/Content/Data/` |
| 4. Import everything and build the materials | `import.py` | Unreal's Python, no window needed | `/Game/Sleigh` assets and an empty map |
| 5. The game | `game/` | Unreal Engine 5.8, Visual Studio 2022 | `MicroduckSleigh.exe` |
| 6. Check the window, keys and closing | `test_window.ps1` | Windows PowerShell | a log and screenshots |

**The map is empty on purpose.** `ASleighWorld` reads `Content/Data` when the game starts and places the
scenery, lights, trees and presents itself. To move things, change `world.py` and run it again. Only
changed models need a new import.

**Units.** The scene is in metres, with Z up and right-handed axes. The game is four times life size, so one scene
metre is 400 Unreal units, and Y is flipped. `ToUE` in `SleighGame.h` is the only place that converts. At
true size the ducks are 25 cm tall and everything sits very close to the camera.

**The track** is a closed loop of 51.1 m in scene metres. Its tightest bend has a radius of 3.4 m. The
scene was a straight run, so the loop, ground, snow banks and layout are new. The props and their
materials come from the scene.

**The ducks** use one steady stretch of the MuJoCo recording, cut to a repeating 51-sample cycle. Each
duck is 15 separate parts with transforms worked out ahead of time, so there is no skeleton. Stride
length is 0.233 m and the cycle speeds up with the sleigh, up to 3.6 cycles a second. Above that, the feet slide.

**The sleigh** follows the path the lead duck took, so the team bends around corners. Steering, grip, deep
snow and bumping the track edge are a few lines in `ASleighPawn::Drive`, not a physics engine.

**Snowfall** is one mesh of 26,000 flakes. The material moves them in a box that wraps around the camera, and
shrinks the ones close to it.

**Graphics.** Lumen with hardware ray tracing, MegaLights for the 49 lights, Nanite, virtual shadow maps, and DLSS
Super Resolution with Ray Reconstruction. DLSS starts in Quality mode.

## Set it up

The steps were run on Windows with an RTX 5090, Unreal Engine 5.8.3 and the NVIDIA DLSS plug-in 8.9.0.

1. Pick a working folder and set `SLEIGH_ROOT` to it. Without it, the scripts use `C:\Projects\MicroduckSleigh`.
   Copy the Python files there, with `mix.py` from `../christmas-sleigh/`, and copy `game` to `Game`.
2. Copy these from the scene's working folder to `Source-art`: `scene.usdc`, the two `tree_*.usdc` files,
   `rig.json`, the `props`, `dogs`, `tex` and `assets/nv` folders, `assets/ph` as `ph`,
   `sim/final.npz` as `final.npz`, and your MicroDuck USD as `duck.usd`. Set `XMAS_FOLDER` to the name of the
   folder the scene was built in. `remap.py` finds your robot by a file name containing `microduck_allcollisions`; change that
   line if yours is called something else.
3. Copy `DLSS` and `StreamlineNGXCommon` from NVIDIA's plug-in download to `Game\Plugins`.
4. Run the steps. `UE` is your engine folder and `GAME` is the full path of `MicroduckSleigh.uproject`.

```text
python remap.py
python extract.py
python world.py
UE\Engine\Build\BatchFiles\Build.bat MicroduckSleighEditor Win64 Development -Project=GAME -WaitMutex
UE\Engine\Binaries\Win64\UnrealEditor-Cmd.exe GAME -run=pythonscript -script=IMPORT.PY -unattended -AllowCommandletRendering
UE\Engine\Build\BatchFiles\RunUAT.bat BuildCookRun -project=GAME -platform=Win64 -clientconfig=Development -build -cook -stage -pak -archive -archivedirectory=OUT
```

Use the full path of `import.py` for `IMPORT.PY`. The import took about 13 minutes for 190 models.
Packaging took about a minute and a half.

**Scene version.** The game was made from the scene as it stood on the afternoon of 2026-12-18 (Pacific). The scene's train was
rebuilt later that day, so a fresh extract will have the newer train, and its last wagon is not exported.
`extract.py` finds things by their names in the scene, so it needs a change if those names change.

## Test it without playing

The game can drive itself and take its own screenshots, with no window:

```text
MicroduckSleigh.exe -RenderOffscreen -ResX=2560 -ResY=1440 -ForceRes -autodrive -softquit -shots=3,22,60,112 -quitat=116 -shotdir=FOLDER -unattended -NoVSync -stdout
```

`-shots` and `-quitat` are in seconds. `-softquit` closes the game the way a player would. `-dlss=0` to `4` picks
a DLSS mode and `-nort` turns ray tracing off. Lines starting with `SLEIGH` report the
graphics state, each screenshot and the frame rate.

## Things worth knowing

- Unreal's Python hands out **copies** when you loop over a mesh's `static_materials`. Changing them does nothing, with no error,
  and the whole world comes out in grey checkerboard. Use `mesh.set_material(i, material)` and read it back.
- Editor subsystems such as `StaticMeshEditorSubsystem` are `None` when a script runs through
  `-run=pythonscript`. Set Nanite through the mesh's own `nanite_settings` instead.
- The DLSS plug-in hung when the engine shut down normally, both in an editor build and in the packaged game. The game now
  leaves from `OnEnginePreExit`, after the world and sound have closed and before the plug-in unloads. The cause in
  the plug-in was not found.
- Canvas text drawn with Slate's default font shows nothing, because the canvas needs a real `UFont`. The game
  uses the engine's Roboto.
- The custom data pins for clear coat are not available to Python as material properties. A
  `MakeMaterialAttributes` node reaches them.
- Snow on the trees was 9 million triangles a tree. Swapping each clump for a 20-sided blob brought a spruce's
  snow down to 712,500, and it looks the same from the track.
- Test early with screenshots the game takes itself. They showed every one of the visual problems above.
- Windows will not let a background program take the front window. Posting key messages straight to the game
  window works, and no other program gets the keys.

## Known limits

- The ducks' feet slide a little at speed.
- The dogs' coats and the trees are simpler than in the rendered video. The dogs keep their skin texture but
  lose the individual hairs.
- The camera can pass through a pole or a decoration on tight bends.
- The best time is forgotten when the game closes.

## Validation

Checked on 2026-12-18 on one RTX 5090 at 2560 x 1440, with DLSS Quality and ray tracing on:

- The packaged game drove itself through a full three-lap race in 1:41.6 with 104 of 120 presents. It averaged 145 frames
  a second, and 99% of frames took 7.9 ms or less.
- In a real window, posted key presses started the race, drove, steered, boosted, went back to the title and quit.
- Not tested: a real controller, the sound by ear, or any other PC.

These published copies were tidied afterwards: the working folder became `SLEIGH_ROOT`, and fixes first
run as small separate scripts are now in `world.py` and `import.py`. The Python files compile, but the whole
chain has not been run again from the start. There are no automated tests.

## Credits

See the [scene's credits](../christmas-sleigh/README.md#credits) for the trees, textures, robot and music. DLSS is NVIDIA's plug-in
and has its own license.
