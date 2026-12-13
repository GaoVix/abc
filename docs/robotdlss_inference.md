# RobotDLSS observations in ABC eval

`eval_robotdlss.sh 0|1|2|3` uses the corresponding `eval0/1/2/3.sh` seed
group and the same checkpoint, physics, CaPE, RTC, horizon and policy settings.
Each group runs its five seeds serially to avoid loading five renderers on the
same GPU. The original launchers and disabled-by-default eval behavior are unchanged.

Install once in the existing ABC environment:

```bash
uv pip install --python .venv/bin/python -r requirements-robotdlss.txt
```

The official RobotDLSS code is pinned to commit
`8e80aa7b274fc07bb08ead32be4ed2147eef3327`. Its weights are pinned to revision
`221554f2e46e4896d3dfb2d02c756de5589b7c1c`. FLUX uses the official
`black-forest-labs/FLUX.2-klein-4B` revision
`e7b7dc27f91deacad38e78976d1f2b499d76a294`, the same snapshot as the video demo.
The snapshot passes through the official loader unchanged. Existing local
snapshots can be supplied with `--robotdlss.flux /absolute/path`.
The first Hub download requires network access and any required Hub access.
Existing local model folders can also be supplied with `--robotdlss.model`.

Start a short closed-loop run before a full sweep:

```bash
NUM_WORLDS=1 NUM_CHUNKS=3 bash eval_robotdlss.sh 0 --robotdlss.save-frames
```

This runs all five seeds in group 0, one world and three chunks each. It prints
a detached worker PID and group log. Full group: `bash eval_robotdlss.sh 0`.
Use `GPU_ID=1`, `CHECKPOINT=/absolute/path.pt` or `ROBOTDLSS_OUTPUT_BASE=/data/...`
as needed. A second renderer GPU can be selected with `--robotdlss.device cuda:1`.
`ROBOTDLSS_FOREGROUND=1` runs synchronously instead of detaching. Extra CLI
options are forwarded as individual arguments. No training or full sweep is
started by installing the adapter.

## Memory semantics

The public `RobotDLSS.render()` creates fresh state each call. Calling it
independently for every observation would lose history. ABC instead keeps ONE
invocation of the official `robotdlss._core.stream_memory.stream` running per
episode, using its existing `frame_at` callback to wait for the next simulator
observation. A read-only PyTorch forward hook copies the generated image for
the policy before the stream waits again. It does not change the output or
replace any model method. The official reference algorithm owns the first-frame
anchor, previous-frame tokens and long-term banks throughout the episode.
This adapter uses an internal official entrypoint, hence the pinned release.
The renderer runs in a persistent spawned process. ABC's policy process retains
strict deterministic algorithms. The official renderer uses its normal torch
settings separately: CUDA nanmedian in its depth input is incompatible with
ABC's strict deterministic mode. No depth channel or official model operation
is removed to work around that conflict. CPU numpy frames cross the process
boundary; model weights and episode memory stay resident in the renderer.

- Frame 0 creates the official anchor and enters the memory bank.
- Frame 1 uses frame 0 as previous context and reads the existing bank.
- Later observations retain the anchor, previous tokens, and officially selected
  long-term frames. Bank admission/thinning is the official policy, not storage
  of every image forever.
- Reset closes that invocation and starts a fresh episode. Episodes never share
  banks; the model weights stay loaded.
- Repeated observations at the same simulator timestamp reuse the output and do
  not advance the stream. Timestamps are simulation time, not rendering wall time.

Conversion happens once for each **policy observation**, not every physics step
or debug-video render. With execute=15 and RTC lead=4 these are initially control
steps 0, 11, 26, 41, ... . Conversion completes before the RTC policy thread is
submitted, so RGB, state and camera poses describe the same simulator instant.
The normal RTC loop then executes the same remaining actions and waits as usual.

## Images and geometry

All three raw MJWarp cameras are supplied jointly, with MuJoCo depth,
segmentation, focal lengths and current OpenGL camera poses from exactly the
same live state. The top camera fixes the episode coordinate frame; left/right
poses update each observation. Official reference mode, temporal and memory
are always enabled, at short side 512 by default.

The image transform is called **inside SimTaskEnv immediately before its only
policy Pillow resize**. It receives the original CHW 1024x768 RGB, never an
already-resized 224x168 image. There is no discarded preliminary policy resize.
The rest of the original observation builder produces state, prompt, camera
intrinsics, camera poses and arm-base transforms unchanged. Policy image
normalization, model, noise sampling, action decoding, physics, reward and RTC
rollout code are unchanged.

The official packer rounds its output to 688x512, whose aspect ratio differs
slightly from 1024x768. To retain the complete original field of view without
changing policy CaPE intrinsics, input RGB/depth/ids are symmetrically padded
by four columns on each side (1032x768). RGB uses edge padding; depth is invalid
and ids unknown in the padding. The official model's output stays unmodified.
The original Pillow resize uses a fractional source box to exclude exactly
these added margins, yielding the usual 224x168 image. Its default resampling
filter is unchanged. There is no extra RGB interpolation step before that
Pillow resize beyond the official model's own input packing.

The active path is:

```text
raw ABC cameras 1024x768
  -> symmetric padding to preserve the full camera field of view
  -> unmodified official RobotDLSS reference stream, temporal + memory
  -> original Pillow resize to 224x168 (exclude padding with source box)
  -> original policy normalization and inference
```

The intrinsics in memory.jsonl describe the **renderer** input/output grid;
they are never substituted for the policy's original camera_intrinsics.

Bundled reference photos/masks are the same eight reference entries used for
the preceding dishrack video demo. They are appearance references, not aligned
same-camera photographs. IDs: background 0, both arms 1, rack 10, three plates
11–13. The first adapter supports the three-plate dishrack scene and CPU MuJoCo
worlds (`--parallel-worlds 0`) used by eval0–3. Unsupported scenes/world batching
are rejected rather than silently mixing memory.

Every output directory contains `robotdlss/inference.json` (settings and official
source hashes), then an episode directory with `instances.json` and
`memory.jsonl`. In frame 1's log, `context_roles` includes `prev`,
`cached_anchor=true`, and `memory_supplied=true`; its bank includes time 0.
`--robotdlss.save-frames` saves the unmodified official canvas PNGs (including padding) at these observation times.
The existing `--save-video` still records the original simulator debug video.

This is a synchronous quality-first observation path. The earlier offline demo
took about 204 seconds for 121 three-camera frames on the local GPU; that is
not real-time policy throughput. No success-rate improvement is assumed.

## Validation

Nine CPU regression tests cover actual official stream execution with a tiny
test model, second-frame context, episode isolation, worker failures, timestamp
limits, nested asset body IDs, pre-resize image routing, disabled-path pixel identity, padding/FOV and unchanged CaPE intrinsics. Run with
`python -m unittest discover -s tests -p test_robotdlss_inference.py -v` after
installing the optional requirements.

Actual official GPU weights produced pixel-identical online and public offline
outputs for three frames of all three cameras at short side 512 (maximum uint8
difference zero). A real ABC/MJWarp two-episode smoke used the existing RTC loop,
six observations and 90 actions per episode, compared against a conversion-disabled
baseline. All non-RGB policy observation fields, sampled noise and RTC prefix
inputs were exactly equal under the hold-state stub policy. Spies verified that
conversion preceded the sole Pillow resize and left qpos/qvel/ctrl/simulation
time unchanged. All later observations read the same episode history and both
new episodes started fresh; parent policy deterministic mode stayed enabled.
This smoke used a hold-state stub policy, not the remote 100k checkpoint. All 20 effective eval configurations match eval0–3 except the renderer enable
flag and output directory. Operational differences are serial seed scheduling,
EGL for auxiliary geometry, and detached output/log handling. Four seed
groups/20 commands passed actual Tyro parsing;
detached process/session isolation, serial execution and failure exit-code
persistence were checked with a CPU stub. A learned-checkpoint evaluation and
success-rate comparison still require running the launch command on the server.
