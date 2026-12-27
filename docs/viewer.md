# Viewer guide

## Playback and Viser

Play a trained on-policy learner with the task saved in its checkpoint.

```sh
newrl play checkpoint=path/to/checkpoint.pt
```

Playback prints a short status board (task, step, resets, viewer URL) and hides
Warp's per-kernel load lines. Set `status=false` for the previous logs.
Playback defaults to four worlds and deterministic actions. Use `num_envs=1`
for a single world, `deterministic=false` to sample actions, or
`viewer=none steps=100` for a headless run.
Use `uv run --extra viser newrl play task=AnymalLocoFlat viewer=viser`
to open playback in a browser. Both web viewers use port `8081` by default.
If it is unavailable, they request a free port from the operating system and
print the resulting URL. Set `viewer.port` to choose a different preferred
port. A value of `0` always requests an OS-assigned port. `viewer.host` changes
Viser's listen address.
Both `play` and `play-timeline` accept `speed=0.25`, `speed=0.5`, or
`speed=1` (default). For example, run
`newrl play task=SpotLocoOffice num_envs=1 speed=0.5`.
Change **Speed** in the browser during live playback or timeline history.
The selection also applies when returning to live simulation or branching.
Playback speed changes wall-clock pacing only. Physics steps and trajectory
timestamps stay in simulation time. Headless runs remain unrestricted at
the default speed. Set `viewer.fps` for MP4 or USD exports.

In the browser's **Robot view** panel, choose a world and robot, then enable
**Follow robot**. Enable **Camera frustums** to see the selected robot's
camera mount and field of view. Use **Camera** if the robot has several
cameras. Active cameras show their latest RGB or depth image on the frustum.
For a Gaussian camera, enable **Gaussian scene** to display its full splat cloud
in the selected world. The first enable loads and uploads the cloud to that
browser client, which can take time for large scenes.
In depth images, near surfaces appear brighter and invalid pixels are black.
Training discards unused observations by default. For playback, set
`discard_unused_obs=true` to skip observation groups that the learner does
not use. This is the default for `play-timeline`. Playback without a learner
can skip all observation groups using this option. Set
`discard_unused_obs=false` to keep simulator camera images available in Viser.

## Score checkpoints and record videos

`newrl eval` runs one episode in each of many worlds and reports success, return,
endings and per-term reward sums.

```sh
newrl eval checkpoint=run:<run-id>:10000 ema=true video=success:1,fail:2
```

- `video` picks episodes to record: `first`, `success`, `fail`, `best` or `worst`
  with a count, or `world:<index>`. The clips show the episodes that were scored,
  rendered from recorded body poses. Success means a positive episode sum of the
  `success_group` reward group, `task` by default.
- `ema=true` acts with the Polyak-averaged actor, in `play` too.
- `by=<mdp_state field,...>` reports results in bins of values drawn at reset,
  such as commands. Several fields form a grid; a vector field uses its first
  value. Success and failure clips spread over the first field.
  `fields=<field,...>` averages MDP state fields at the end of the episodes.
- `iterations=2500,10000` scores several saved iterations of `checkpoint=run:<id>`.
- `log=true` adds the scores and clips to the run's Trackio entry, under `eval/`
  or `eval_ema/`.

Results and videos go to `outputs_train/<task>/evaluations/`, or to `output=`.
Recording renders through EGL without a display.
`viewer.distance`, `viewer.azimuth`, `viewer.rise`, `viewer.width` and
`viewer.camera` set the shot, for `newrl play viewer=mp4` as well. A task with
goal points draws them as orange dots and, by default, holds the camera still.

## Custom viewer

The Python viewer backends and presets live in `newrl.visualizations`. The
frontend source and npm configuration live in `viewer/`.

The experimental browser viewer renders Newton meshes and static Gaussian
scenes with Three.js and Gaussian Splat Lite. Build it from a source checkout
with Node.js 22.12 or newer.

```sh
npm --prefix viewer ci
npm --prefix viewer run build
uv run newrl play task=AnymalLocoFlat viewer=browser num_envs=1
```

Rebuild the browser bundle after updating the NewRL checkout. The server checks
the generated bundle protocol at startup. For SSH forwarding, run the build
on the simulation host and reload the forwarded URL.

Open the loopback URL printed by playback. The browser interpolates poses and
smooths the selected follow target while preserving manual orbit controls.
Use **Deterministic actions** to switch between the policy's deterministic and
stochastic actions while playback is running or paused. The initial setting
comes from `deterministic`, and a change takes effect on the next policy step.
It is shared by viewers connected to the same playback session. It is disabled
when no policy is loaded. This control is also available in `play-timeline`
and `play-attach`.
For parkour, open **Task settings**, choose **Course** and **Level**, then
click **Apply and reset all**. The choices come from the loaded terrain.
**Auto** distributes courses across worlds or restores the configured level
schedule. Applying starts all playback worlds from fresh MDP state, including
the seeded random streams. Ordinary resets keep the selections. Changes work
while paused and affect all clients of this viewer. They leave an attached
training run and its checkpoints unchanged. Timeline history disables editing,
and branching restores the choices saved with that decision.

Tasks opt in by overriding `MDP.playback_settings()` to return a dictionary of
`PlaybackChoice` entries and `MDP.apply_playback_settings(values)` to consume
the complete validated selection on the bound instance. Expose only independent
reset-time choices that preserve scene geometry, observation and action shapes,
and policy compatibility. No controls appear for tasks with no choices.

Turn off **Follow** and click the viewport to move with **WASD**. Use **Q**
to descend and **E** to ascend. Hold **Shift** to move faster or **Ctrl** to
move more slowly. **X** also slows movement when the viewport has focus,
including for keys that Chrome reserves as Ctrl shortcuts.
Press **Space** in the viewport or click **Pause simulation** to stop
simulation stepping. **Reset selected** restores the followed world;
**Reset all** restores every world. Reset is available only in live playback,
including while paused at the latest step, and is disabled while scrubbing the
timeline. The camera and recording remain active while paused.
Use `viewer.port` to select the preferred port. The **Scene** panel toggles
ground (collision terrain), scan mesh (height-scan tessellation), robot visuals,
collision geometry, camera frustums, and individual
Gaussian clouds. Frustums follow the selected world and remain available
when playback skips camera observations.
**Shadows** is on by default for mesh and plane terrain and turns off while
a Gaussian cloud is visible. Only robot geometry in view casts shadows.
**1 m grid** is on by default. Toggle it under **Scene** to hide or show the
world-aligned grid. Fine lines fade smoothly with distance.
On mesh terrain, enable **Terrain triangles** under **Scene** to inspect
the triangle edges. The overlay follows **Ground** and **Scan mesh**
independently. Generated terrains keep native boxes and heightfields on
**Ground** and the tessellated scan surface on **Scan mesh**. Hiking and other
mesh-only terrains show the same triangles in both items so you can toggle
them apart. The viewer builds the overlay the first time it is enabled.
Hide the scan overlay with `viewer.terrain_scan_mesh=false`.

In `SpotLocoOffice`, green marks the active goal and blue marks the next
waypoint. The blue marker disappears when guidance is off or the waypoint
coincides with the goal. Toggle each under **Markers → Task**. To show
guidance for every goal, run

```sh
newrl play task=SpotLocoOffice task.mdp.guidance_probability=1.0 num_envs=1
```

Under **Markers → Sensors**, **Height scan (terrain_scan)** shows small
green dots at first hits. **Scan rays (terrain_scan)** draws amber lines
from the mount to those dots and starts hidden. Toggle them independently
to inspect occlusion at walls and stairs. Missed rays have no marker.
For perspective scans the browser reconstructs both overlays from one
FP16 range per ray and the mount position and yaw at capture time. Live
playback streams only the selected world's scan and omits it when both
overlays are hidden. Timeline frames retain all scan data for replay.
These display settings leave policy observations unchanged.

The **Building** panel controls a visual copy of the
static terrain. **Auto** follows the selected target's elevation even in free
camera mode. It hides the storey above and fades geometry between the camera
and the target. Select a floor manually to inspect it, or **Full building**
to see both levels without fading. Workstations fade as a unit when they
obstruct the target. Hide desks with **Show workstations** and shared fixtures
with **Show room furniture**. **Show plants** toggles indoor and balcony
plants together. **Walls → Hidden** also hides the balcony guards, interior
partitions, corridor windows and room signs. Glazing is translucent in
the viewer and solid for collision and terrain raycasts.
These controls affect only the browser. Physics and camera sensors always use the
complete building. **Scan mesh** starts off for the office. Enabling it or
**Terrain triangles** shows the full mesh through the cutaway.
Gaussian clouds load the first time they are enabled. Pass
`viewer.splat_path=/path/to/scene.ply` (or `.spz`) to add a cloud already aligned to
simulation coordinates.

Generated terrains show a coordinate frame at each tile origin by default.
Toggle **Terrain origins** under **Markers**, or start with
`viewer.terrain_origin_frames=false` to hide them initially. Custom playback
scripts can register a `Marker` from `newrl.core.markers` with
`viewer.add_marker()` before the first frame. Markers accept world poses or a
Newton body index and a body-relative pose. Use `viewer.set_marker_pose()`
to update a marker during playback.

Velocity tracking tasks draw the commanded planar velocity in blue and the
measured planar velocity in orange for the selected world. Both arrows use
the same scale. The command is the one the policy sees for the next decision.
Toggle either arrow under **Markers → Task**, or set `viewer.task_visualizations=false`
to skip task and sensor marker reads entirely. Height-map sensors draw green
dots at valid terrain intersections for the selected world. Toggle each map
under **Markers → Sensors**. Contact sensors configured with `track_contact_pose=True`
draw cyan dots at the current stance (`current_contact_pose_w`, hidden until
that foot is loaded) and pink dots at the last completed stance
(`last_contact_pose_w`, committed on lift-off). Toggle them under
**Sensors**. The panel groups rows into **Sensors**, **Task**, **Estimators**,
and **Scene**. A section checkbox toggles every row under it. Learner markers
belong in **Estimators**; applied forces and terrain origins belong in **Scene**.
Timeline frames keep the marker values
that were drawn when the frame was published.

A learner can draw its own quantities, such as a state estimate, which no
environment read can supply. It declares markers from a `visualizations()`
method and publishes their inputs from `act` under the reserved
`visualization` key of the transition; the play loops hand the latest decision
to the playback adapter with `set_inputs`. The environment never stores these
values, so a timeline rewind does not restore them. Such markers stay hidden
until the first decision is published, and they pair a decision-time value
with the pose read when the frame is published, which lags it by one control
step, as the velocity arrows do.

`G1LAFAN1Tracking` shows a translucent G1 ghost at each world's current
reference pose. Toggle **Reference motion** under **Markers → Task**. Each ghost
follows its own clip and frame, including when scrubbing the timeline.

Open **Camera preview** to inspect the selected world's cached RGB or depth
images. Enable **Show on frustum** to display the same image in the 3D scene.
Cameras already used by the simulator are available by default. Set
`viewer.camera_preview=true` to activate other configured cameras, including
Gaussian cameras whose observations were pruned. The latter can trigger
the gsplat CUDA build. Camera images are available during live playback,
including while paused.

The **Performance** panel shows browser FPS, main thread time per frame, draw
calls, and simulation speed relative to wall time. When `nvidia-smi` is
available, it also reports device-wide utilization and memory for the host GPU
running the simulation. The browser can render on a different GPU.

The viewer is designed for SSH port forwarding, where round trips are long and
bandwidth is limited. Forward the printed port to any local port and open it on
the laptop; the viewer accepts same-origin requests from any loopback port.

- **Scene.** `/scene.json` holds only metadata and is revalidated with an ETag
  on every load, because the same port can serve another scene on a later run.
  Mesh arrays travel in a few content-addressed `/geometry/<hash>.bin` bundles
  (one for small meshes, one per mesh of 1 MiB or more), byte-shuffled and
  gzip-compressed. Their URLs change whenever their bytes do, so the browser
  caches them, and textures, as immutable across sessions. A reload of an
  unchanged scene transfers only a `304` for the manifest. When a reconnected
  tab finds a different manifest, it reloads itself.
- **Frames.** The `/stream` WebSocket pushes binary frames: a JSON header, then
  little-endian arrays. Each client receives only the chunks that changed since
  they were last sent to it, so static terrain is sent once. Pose batches,
  ghosts and markers hidden in the browser are not sent until shown again. The
  client acknowledges each frame; the server stops sending while more than
  256 KiB or 12 frames are unacknowledged, so a slow link or busy tab skips to
  the newest frame instead of accumulating a backlog. Pause and speed changes
  are pushed on the same connection. Timeline history stores complete binary
  frames in the same format.
- **Publication.** After the first frame, the viewer computes body-attached
  shape poses on the host from one `body_q` copy instead of one device
  synchronization per shape batch, and skips static batches.

The Performance panel reports the bytes and time for the initial scene
(zero when served from the browser cache), time from navigation to the first
frame, bytes received, receive rate, received frames per second, and the longest
gap between frames in the last second. Byte counts include HTTP responses
reported by Resource Timing and WebSocket frames.

The scene loading indicator covers the manifest and every geometry bundle and
texture before the viewport is marked ready. Gaussian clouds remain lazy and
load only when enabled in the Scene panel.

Use **Record** and **Stop & Save** to capture the live viewport at up to 30 FPS.
NewRL saves the video in `recordings/` under the directory where you launched
`newrl play`. Set `viewer.recording_dir=/path/to/recordings` to choose a different
directory. The viewer uses H.264 MP4 when the browser supports it and WebM
otherwise. The saved path appears in the viewer. Keep the tab and playback
open until the save completes.

## Watch training with play-attach

Start training and copy the monitor command printed by the trainer into another
terminal. For example, to retain a full checkpoint every 500 iterations and
refresh a single preview every 25 iterations, use

```sh
newrl train task=AnymalLocoFlat algo=ppo checkpoint_interval=500 preview_interval=25
```

Use the short run ID or timestamped directory name from any working directory,
or pass the run directory directly. Replace the example ID with your own.

```sh
newrl play-attach c674cbfe
CUDA_VISIBLE_DEVICES=1 newrl play-attach ~/workspace/newrl/outputs_train/AnymalLocoFlat/checkpoints/20261226-102030Z-c674cbfe num_envs=8 auto_refresh=false
```

The playback process needs access to the run directory and the task and
algorithm packages. Use `--project NAME` before the target for project runs.
Playback uses four worlds and deterministic actions by default. Use
`deterministic=false` to sample actions. The monitor checks for newer
iterations every two seconds, including while paused. Each refresh loads
weights and normalization buffers, resets all playback worlds and policy
carry, and clears trajectory history. The camera and scene stay open.

The browser's **Training** panel shows the loaded and latest saved iterations.
Disable **Auto-refresh** to keep watching a fixed policy. **Load latest**
applies a newer saved policy. **Request checkpoint** asks rank zero to publish
a preview at the next update boundary. With auto-refresh off, use **Load
latest** when the preview arrives. Before the first save, attaching requests
a preview automatically.

The trainer atomically replaces `preview.pt` with the policy and config,
excluding optimizer state. Scheduled previews default to off.
Requests are available when either interval is positive and require write
access to the run directory. If both intervals are zero, monitoring is disabled.
Older trainers and finished runs support playback from existing checkpoints
without on-demand requests.

### Run playback locally over SSH

Run these commands on the playback machine. Use a configured OpenSSH alias
or `user@host`. The short form searches the remote workspace's
`outputs_train/*/checkpoints/` directories. The default workspace is
`~/workspace/newrl` on the server.

```sh
newrl play-attach lightyear:c674cbfe
newrl play-attach lightyear:c674cbfe remote_workspace=/srv/newrl num_envs=2
newrl play-attach user@server:/srv/newrl/outputs_train/AnymalLocoFlat/checkpoints/c674cbfe
```

Build the browser bundle locally. Open the local URL printed by playback.
The laptop runs the simulator, inference and viewer, so install compatible
NewRL and project packages and make any referenced assets available locally.
The host must support noninteractive SSH and `python3` (3.8 or later).
Check `ssh -o BatchMode=yes lightyear python3 --version` if connecting fails.

One SSH session polls for updates. A worker downloads changed previews and
newer full checkpoints into a temporary directory, checks each snapshot and
atomically replaces the cached file. Disabling auto-refresh still downloads
updates for **Load latest**. After the initial load, playback keeps running
with its current policy through SSH interruptions and reconnects automatically.
**Request checkpoint** writes the request on the remote host. The cache is
removed when playback exits. For lower bandwidth, use scheduled previews
with an interval that divides the full checkpoint interval.

## Rewind and branch a rollout

```sh
uv run newrl play-timeline task=AnymalLocoFlat
uv run newrl play-timeline checkpoint=path/to/checkpoint.pt deterministic=false
```

`play-timeline` opens one world in the custom viewer. The bottom timeline
shows simulation seconds and the retained time range. Scrub it or select
**Play history** to pause the live simulation and inspect the recorded poses.
Click an orange episode marker to jump to the reset at that time. Use
**Show terminal** or **Show reset** to switch between the two poses.
**Branch from here** restores the selected decision frame and
resumes simulation. With `deterministic=false`, the policy samples fresh actions.
The original run remains selectable while its frames are retained. Terminal
poses can be viewed, and their following reset poses are valid branch points.
**Return to live** shows the current simulation, which stays paused until resumed.

History lives in RAM for the current session. New frames evict the oldest
across all branches when the history reaches `history_frames` (3000 by default)
or `history_mib` (256 MiB of pose and tensor data by default).

## Gaussian camera sensors

Projects with a static Gaussian splat PLY can use `GaussianCameraConfig`
from `newrl.sensors` with `RGBCameraObservation` or `DepthCameraObservation`.
Set `mode` to `rgb`, `depth`, or `rgbd`. Configure `world_from_cloud` to
align a standalone PLY and install the `gsrender` extra with `uv sync --extra gsrender`.
Gaussian cameras default to 20 Hz. Set `frequency_hz` to change the rate or
`update_every` to specify a fixed number of control steps between frames.
Gaussian depth measures expected forward-axis depth and reports pixels below
`min_alpha` as invalid.

## Baked indoor scenes

Build the browser bundle as above. Use a [cooked interior](../tools/interiors/README.md)
containing collision.ply, navigation.npz and optix/surface.npz. The examples use
local RoboHome bundles, which are excluded from Git.

```sh
newrl play task=SpotLocoIndoor viewer=browser num_envs=1 viewer.paused=true
newrl play 'task=SpotLocoIndoor(directory=benchmark-results/robohome/corridor)' viewer=browser num_envs=1 viewer.paused=true
```

The preset uses Spot velocity tracking and starts at the graph node with the
greatest clearance. Studio is the default. Under **Scene**, disable **Cutaway**
to see above 1.1 m, enable **Navigation graph** to see connected samples, or
switch off **Baked interior** and enable **Ground** to inspect collision geometry.
The baked mesh follows the selected world. Its texture must fit one 8192 × 8192
atlas. Cutaway only affects the browser.

For the optional two-sample RGB-D head camera use the OptiX environment and open
**Camera preview**.

```sh
scripts/optix.sh -m newrl.cli play 'task=SpotLocoIndoor(cameras=(rgb,depth))' viewer=browser num_envs=1 viewer.camera_preview=true
```

## Reconstructed scenes

Use the standalone gsrender editor to record a camera trajectory and export
`terrain.ply` and `terrain.json`. Set `ReconstructedTerrainConfig.directory`
to the exported terrain directory. Use the source `scene.json` as
`GaussianCameraConfig.source` or `viewer.splat_path` to apply the same
`worldFromSource` transform used during terrain export. For Gaussian camera
sensors, the manifest needs a 3DGS PLY in `cloud` or `renderCloud`.

The editor setup and manifest format are documented in the [gsrender repository](https://github.com/LearningFromEmbodiedExperienceLab/gsrender).

On a development machine with a sibling gsrender checkout, first install the
extra to resolve the backend dependencies, then overlay the local package.

```sh
uv sync --extra gsrender
uv pip install --python .venv/bin/python --no-deps -e ../gsrender
uv run --no-sync newrl play ...
```

Run the editable install again after a project sync to restore the overlay.

## Chrome WebGPU troubleshooting

On Linux with an NVIDIA hybrid graphics setup, check `chrome://gpu` if Chrome
reports that WebGPU is unavailable or picks the integrated GPU. If you have
the `webgpu-chrome` launcher, pass it the URL printed by playback. The
equivalent command uses a dedicated Chrome profile and forces NVIDIA offload
with Vulkan on X11. Set `VIEWER_URL` to the printed URL before running it:

```sh
__NV_PRIME_RENDER_OFFLOAD=1 \
__GLX_VENDOR_LIBRARY_NAME=nvidia \
__VK_LAYER_NV_optimus=NVIDIA_only \
google-chrome-stable \
  --user-data-dir="${XDG_CONFIG_HOME:-$HOME/.config}/webgpu-chrome" \
  --ozone-platform=x11 \
  --enable-unsafe-webgpu \
  --use-angle=vulkan \
  --enable-features=Vulkan,VulkanFromANGLE \
  "$VIEWER_URL"
```

Use that profile for local viewer sessions. Append `?renderer=webgl` to the
viewer URL to explicitly select WebGL2 if WebGPU is still unavailable or unstable.
