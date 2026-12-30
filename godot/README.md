# Fraktal viewer (Godot 4)

A real-time viewer for one exported tile (ADR-0011 phase 4, plan in
[docs/research/godot-prototype-plan.md](../docs/research/godot-prototype-plan.md)). Slice 1: drive a
car over the tile. The world is read from the files `fraktal scene` writes; the viewer generates and
simulates nothing.

## 1. Export a tile (no Blender)

```bash
uv run fraktal generate --seed 0 --fallback procedural --biome dense_urban --out data/worlds/dense
uv run fraktal scene data/worlds/dense --out data/scene_dense --size-m 500
```

`scene` writes `scene.json`, `mesh_*.npy`, `ground*.npy`, `ground_height.npy` and `start.json` (a spot
on the longest road). About 17 MB for a 500 m tile at 0.5 m.

## 2. Install Godot 4.7.2 (standard build, not .NET)

MIT licence, one executable, no installer. Verify the zip against `SHA512-SUMS.txt` on the release page.

- **WSL:** download `Godot_v4.7.2-stable_linux.x86_64.zip` from
  <https://github.com/godotengine/godot/releases/tag/4.7.2-stable>, unzip it somewhere on disk.
- **Windows:** download `Godot_v4.7.2-stable_win64.exe.zip`, unzip it, and copy the tile folder to a
  Windows path (reading `\\wsl.localhost\...` works but is slow to load). The project is
  `godot/project.godot`; the `godot/` folder is all it needs, plus `assets/` next to it (pass
  `--assets DIR` if you move it).

## 1b. Cars, people and drones that move (optional)

```bash
uv run fraktal scene data/worlds/dense --out data/scene_dense --size-m 500 --agents
```

`--agents` also writes `agents.json`, `people.json` and `drones.json` (a 300 s loop by default; `--duration-s`,
`--cars-per-km`, `--people-per-km`, `--drones`, `--seed`). The viewer replays them in a loop: the same rounded cars and
figures as the Blender scene (`godot/shapes/agent_shapes.json`, written by `scripts/godot/export_shapes.py` from
`blender_scene.py`), interpolated between samples. The simulation covers the whole world, so cars that are off the tile
are hidden until they drive back in. This is a replay, not a live simulation: at the end of the loop every agent shrinks to nothing and grows back over a second and a half, rather than all of them jumping. People walk on the pavement (a 1.8 m strip beyond the kerb; Manila-Quezon and Nairobi, 1.5 m in Khartoum), cross a road only at a junction, and go round poles, trunks and parked cars. Cars and people are solid: you stop at them, but they do not react to you. The fine road and pavement wear (patches, stains, cracks) is left out of the viewer; it is for the Blender render. `--no-agents` skips them.

## 3d. Record a clip (offscreen, no interaction)

Godot's own movie writer renders every frame at a fixed rate, so the clip does not depend on how fast the
machine is. Bake a run into the tile (`fraktal sim-bake WORLD RUN --out SCENE --fps 12` writes `agents.json` and
`people.json`), then:

```bash
godot --path godot --rendering-driver opengl3 --resolution 1280x720 --write-movie clip.avi --fixed-fps 30 \
  --quit-after 900 -- --scene SCENE --mode drone --nohud --t0 30 \
  --cam 31,290,28,-1.57,-0.6 --cam-to 31,150,20,-1.57,-0.65 --cam-s 30
ffmpeg -i clip.avi -c:v libx264 -crf 20 -pix_fmt yuv420p -movflags +faststart clip.mp4
```

`--cam` and `--cam-to` are `x,y,z,heading,pitch` in tile coordinates; the camera glides between them over `--cam-s`
seconds of replay, starting `--t0` seconds into the run. On an Intel UHD 630 a 720p clip renders at about 0.9x real
time. The procedural tiles are tree-lined and small, so pick the camera by looking at a few stills first.

## 3. Run

The first time, once per checkout, build Godot's script cache (without it `class_name` scripts are not
found):

```bash
godot --headless --path godot --import
```

Then:

```bash
# WSL: use OpenGL. Vulkan under WSLg falls back to a CPU rasteriser (llvmpipe), far too slow.
godot --path godot --rendering-driver opengl3 -- --scene data/scene_dense

# Windows (PowerShell), same project, native Vulkan or OpenGL:
.\Godot_v4.7.2-stable_win64.exe --path godot -- --scene C:\fraktal\scene_dense
```

What the viewer loads: the relief ground and its colours, buildings with their materials, trees and poles
(stand-ins), road markings and wear, props (jeepneys, stalls, parked cars from `propgen`), compound walls with
their plasters, overhead cables, and the box cars parked along the road. Stored colours are display values
(Blender renders with a raw view), so they are used as sRGB colours here, like the ground. It does not
simulate or generate anything, and has no labels or depth.

**This machine (WSL2 on Windows, checked 2026-11-15):** WSLg works (`DISPLAY=:0`, 1920x1200), and OpenGL is hardware
accelerated through Mesa D3D12 on the Intel Iris Xe, so the NVIDIA card stays free for other jobs. Godot 4.7.2 is
unpacked to `~/.local/opt/godot-4.7.2/` (zip checked against `SHA512-SUMS.txt`). A 500 m Manila-Quezon tile, with
about 5.5 million primitives, runs at 35 to 65 fps. For a screenshot without driving:
`godot --path godot --rendering-driver opengl3 -- --scene DIR --bench 6 --shot out.png`.

Three modes; keys 1, 2 and 3 switch, and the new one starts where you are.
- **1, car:** W/S throttle and brake, A/D steer, Space handbrake. A chase camera.
- **2, person:** W/S/A/D walk (Shift runs), eye height 1.6 m, first person. Click to capture the mouse for looking, Esc to
  release it; the arrow keys also turn and tilt. You slide along buildings, compound walls, trunks, poles, parked cars and the people and cars of the replay; a car stops at all of them too. `--cam X,Y,Z,HEADING,PITCH` fixes the camera for a screenshot.
- **3, drone:** W/S/A/D fly along where you look, E up, Q down, Shift fast, up to 400 m. It stops at the ground and at a roof,
  can fly over a building but not into its side.
- R resets to the start. Options after `--`:
`--mode car|person|drone` (start in that mode), `--autodrive` (a scripted run of the current mode), `--bench SECONDS [--shot out.png]` (frame statistics),
`--selftest` (headless check, exit code 0 or 1), `--assets DIR`.

## 3b. A live world (FRK-184)

Instead of the recorded loop, the viewer can show a running simulation: cars and people that stop
for each other and for you. Start the server on the same world and tile, then point the viewer at it:

```bash
uv sync --group sim                       # the websockets package, once
uv run fraktal scene WORLD --out /tmp/scene --size-m 400
uv run fraktal sim-serve WORLD --out /tmp/run --size-m 400 --cars-per-km 25 --people-per-km 40
godot --path godot -- --scene /tmp/scene --live ws://127.0.0.1:8765
```

Both commands default to the world's centre, so the same `--size-m` is all that has to match. The
server waits for the viewer, steps at real time (10 Hz) and the viewer interpolates between snapshots.
Your car is sent to it as the avatar (about ten times a second, only in car mode): traffic follows
and stops for it, and people at a zebra wait for it. It is the one avatar a session has; switch to
person or drone and it is taken away. Everything you did is in `/tmp/run`, and `fraktal sim-replay
WORLD /tmp/run` reproduces it exactly. `--live-selftest` is the headless check (30 frames, the counts,
an ack for the avatar). On WSL point the viewer at the Windows host's address if the server runs
there; the server binds to localhost unless you pass `--host`, and has no authentication.

## 3c. In a browser (FRK-203, a spike)

The same viewer exports to the Web (Godot's Web template, no threads, so any static file server works).

```bash
# once: the export templates for your Godot version, user-level (Godot_v4.7.2-stable_export_templates.tpz,
# 1.3 GB, from github.com/godotengine/godot-builds; check its SHA512-SUMS.txt). Unzip templates/ into
# ~/.local/share/godot/export_templates/4.7.2.stable/ (the web_*.zip files and version.txt are enough).
python scripts/godot/export_web.py SCENE_DIR site/            # the tile and its materials are packed in
python -m http.server 8080 --directory site &
fraktal sim-serve WORLD --size-m 400 --out run --duration-s 600 --port 8765 &
# open http://127.0.0.1:8080/index.html?live=ws://127.0.0.1:8765   (&mode=person for a walker)
```

The query string stands in for the command line (`live`, `mode`). The page publishes
`window.fraktalStatus` (frames, acks, errors, fps, counts) once a second; `scripts/godot/web_probe.mjs`
reads it, and `tests/integration/test_godot_web.py` runs the whole chain in Firefox.

Measured on this box (no GPU, so software GL; a real GPU will do better), 400 m tile, 8 cars and 13 people:
the export is 64 MB on disk (`index.wasm` 38 MB, 10 MB gzipped; `index.pck` 23 MB, the tile and textures),
first frame about 9 s after load, 57 fps in Firefox, 1 fps in headless Chromium (SwiftShader), and
the car avatar's commands are acknowledged each tick in both. Limits met so far: the pack holds imported
textures, not raw files (`tile.gd` loads `res://` textures through `load()`); no threads, no
server-side file access, so a tile is packed at export time. Serving the tile as a download instead,
and a real-GPU frame rate in Chromium, are still open.

## Tests

`pytest -m integration tests/integration/test_godot_live.py` starts a `sim-serve` session, connects
the headless viewer, and replays the run it left. `pytest -m integration tests/integration/test_godot_viewer.py` runs the headless self-test twice on a
generated tile and requires the same final state. It finds Godot through `FRAKTAL_GODOT`, `godot` on
PATH or `~/.local/opt/godot-*/`, and is skipped without one. CI does not install Godot yet.

## Limits

Not the Cycles look, no labels or depth yet, stand-in trees. The live world has no drone or walking
avatar (only your car), and the viewer does not reconnect if the session ends. See the plan doc for
what the engine will not reproduce.

## 4. A Windows demo zip

`scripts/godot/make_demo_zip.py` packs the viewer, one tile (with `--agents` tracks) and the official Godot 4.7.2 Windows
build into one zip that unpacks to a folder with `Run Fraktal.bat` (about 100 MB, nothing to install):

```bash
godot --headless --path godot --import        # builds the script cache the zip carries
uv run fraktal scene WORLD --out data/scene_demo --size-m 500 --agents
uv run python scripts/godot/make_demo_zip.py --scene data/scene_demo \
    --godot-zip ~/.local/opt/godot-dl/godot-win64.zip --out data/dist/fraktal-demo.zip
```

The Godot zip and `SHA512-SUMS.txt` come from the 4.7.2-stable release page; the script refuses a zip that does not match the sum.
Checked on this machine by unpacking it on the Windows side and running the bundled exe: `Fraktal.console.exe --headless --path
project -- --scene tile --selftest` prints the same STATE, WALK, DIVE and AGENTS lines as the Linux build. Note the Windows
build picks the discrete GPU by default; on a machine where that GPU is busy, add `--rendering-driver opengl3` and set the
Windows graphics preference for the exe, or it will share the card.
