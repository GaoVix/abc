# DiT visual shortcut audit

The requested trained policy is the causal state-only time-offset checkpoint
used by evala0–3.sh:

    /data/cape_timeoffset_causal_train_queue_20261202_035152_qvonAg/state_only/100000.pt

Its preparation selects the latest raw message at or before the query time,
without interpolation: state is queried at grid + calibrated offset; action
remains on the original grid. This is the official_causal experiment, separate
from the cubic experiment and the later calibrated-sim training run.

Figure 4 in https://arxiv.org/html/2609.12641v1#S4.F4 motivates comparing effective
action-to-image attention across visual shifts. The existing DiT has the path:

    DINO/CLIP tokens -> camera attention pooling -> DiT cross-attention -> actions

The separate audit entrypoint composes the last two attention distributions.
It does not alter any production model, launcher or checkpoint.

## Measurements

- Deterministically select up to four validation segments per domain and three
  interior frames per segment (up to 24 observations).
- Read architecture, normalization and the fixed camera mean from the selected
  checkpoint. Read validation roots from its saved training config, with
  explicit root overrides available. The existing RGB/state/action alignment
  and calibrated CaPE sidecars are reused, with no temporal resampling.
- Hold state, language, CaPE, action prefix and initial sampling noise fixed.
  Compare clean, identical-input repeat, brightness x0.8/x1.2, contrast x0.8,
  Gaussian blur radius 1.2 pixels and RGB Gaussian noise sigma 0.01 on [0,1].
  The RGB noise is unrelated to training's joint-state noise formula.
- Match the existing ten flow steps, prefix length four and first 15 action
  positions. This offline audit uses the recorded ground-truth prefix, rather
  than a closed-loop RTC policy-generated prefix. Metrics exclude prefix
  positions, comparing positions 4–14.
- Record heads/layers/flow-steps averaged composed attention, camera mass, CLS
  mass, letterbox mass, attention JS divergence, arm-joint deltas in degrees,
  gripper deltas in native units and normalized target-action MSE.
- Run inference without hooks and with hooks on each clean observation; require
  bit-identical outputs, followed by a bit-identical clean repeat. Failure
  invalidates the paired comparison and is reported explicitly.

Forward pre-hooks reconstruct QK probabilities from the actual inputs while
leaving the original attention forward untouched. They are removed after each
sample. Exported letterbox masks come from the existing calibrated direction
tables or recorded source resolutions, without guessing from black pixels.
Letterbox pixels are held bit-identical during perturbations. The spatial map
excludes CLS; raw files retain its probability. Every contact sheet
uses one shared color scale across cameras and conditions for that observation.

## Running on one available GPU

Use the existing ABC virtual environment and existing CLIP assets. No assets
are downloaded, and there is no training, environment rollout or compilation.
After pulling the CaPE branch, execute the detached wrapper with the explicit
checkpoint above. The wrapper prints PID, OUTPUT, LOG and REPORT.
Optional arguments include --device cuda:0, --splits val_real val_sim,
--episodes-per-split 4 and --frames-per-episode 3.
If saved data roots have moved, --real-cache-root and --sim-cache-root select
their actual locations. Do not substitute a different experiment's dataset.

The wrapper uses nohup setsid, /tmp for process temporary files, persistent
audit.log and exit_code. AUDIT_OUTPUT_DIR may select an empty new directory.
The submitting shell opens audit.log before printing the submission paths;
the background worker inherits that file descriptor, so an immediate reader
does not depend on worker scheduling to find the log.
The audit fails rather than overwriting an earlier report. Read report/metadata.json
for its exact checkpoint, roots, time-offset data manifests and completion status.

Each sampled frame has attention.png, arrays.npz and metrics.json. The arrays
preserve the actual normalized RGB, state, target actions, sampling noise,
CaPE maps and composed attention. report/summary.json aggregates the per-domain
measurements. Partial samples and failure metadata are retained after errors.

## Interpreting results

This is a screening test, with no automatic shortcut/no-shortcut verdict.
Large action changes under mild visual perturbations identify sensitivity worth
investigating. Low sensitivity on these samples does not establish robustness
to untested conditions. Attention concentration alone does not demonstrate
correct spatial understanding.

Composed attention is not full attribution: DINO tokens already contain global
context, and gates, values, residual paths and the pooling MLP also affect the
output. Attention on CLS cannot be assigned to one pixel. Padding attention is
not background attention. There are no task-region annotations, changed-camera
tests or isolated background interventions in this first pass. Establishing a
background shortcut requires controlled background-only changes and behavioral
evidence; deployment conclusions also require matched closed-loop task success.
Several retained segments may share a full source sequence, so frame counts
are not independent-trial counts.

## Local validation

Fourteen CPU regression tests cover QK probabilities against PyTorch, unchanged
plain/RTC DiT outputs and parameters with/without CaPE, calibrated sidecar/state
matching, reuse of the checkpoint mean, source roots, exported letterbox masks,
camera/query/CLS accounting and joint/gripper units. A CPU end-to-end smoke also
used an actual local exported video and the existing CLIP text encoder, with a
small randomly initialized DiT. The detached wrapper preserved an exit code of
23 and its log after its submitting parent exited, with PID=PGID=SID isolated
from the submitting process. These are tool checks, not results for the
requested trained checkpoint. That checkpoint and a CUDA device are available
only on the user's node.

## Comparison with LIT Figure 4

The paper's Section IV-E.1 composes action-to-latent and latent-to-image
attention. This applies structurally to DiT's action-to-camera-query and
camera-query-to-image attention. The pooling queries are not LIT's trained
pose-supervised interface; this visualization does not make the models equivalent.

The inspected official LIT main tree and pinned MolmoAct2 dc4aea4 / LeRobot
b34a920 trees do not supply the Figure-4 heatmap-rendering script or original
attention values. The project site's slider crops a pre-rendered
attention-comparison.png: its “50% attention” is a reveal position, not a
probability or heatmap opacity. The paper's numeric color normalization and
head/layer/flow-step choices therefore cannot be asserted to match ours.

Run scripts/render_dit_attention_comparison.py on a completed report to render
its existing arrays, without inference, checkpoint loading or video decoding.
It outputs raw-RGB and attention rows for the real and sim cases with the
largest blur-induced joint RMS, separately for each camera:

- relative: valid-content min/max normalized independently in each panel;
  this makes spatial hot spots visible, but red denotes a panel maximum.
- shared_probability: zero to one maximum over ALL saved observations,
  cameras and plotted conditions; this preserves absolute differences within
  this DiT audit. CLS is excluded from spatial maps and its mass is printed.

Both use an explicitly defined jet-like palette, 45% heat blending and labeled
color bars. Padding stays unchanged. render_metadata.json records each scale,
the selected cases and the common maximum. These are transparent display
conventions, not an exact reproduction of the paper's unknown normalization.
Only the existing six photometric conditions are shown. They do not reproduce
the paper's camera/layout/robot/background/language interventions or establish
matched LIBERO-Plus noise severity.

LIBERO-Plus env_wrapper.py maps sensor-noise conditions to motion blur,
Gaussian blur, zoom blur, fog and glass blur. The first audit's independent RGB
Gaussian noise with sigma 0.01 is not that benchmark's sensor-noise protocol.
Its Gaussian-blur radius 1.2 is also not a verified match to the particular
condition selected for LIT Figure 4.

Sources:
- https://arxiv.org/html/2609.12641v1#S4.SS5.SSS1
- https://github.com/MAGICLAB-NUS/LIT
- https://magiclab-nus.github.io/LIT/
- https://github.com/jianmanlincjx/lerobot/blob/b34a920/src/lerobot/policies/molmoact2/modeling_molmoact2.py
- https://github.com/sylvestf/LIBERO-plus/blob/main/libero/libero/envs/env_wrapper.py
# LIBERO-Plus sensor-noise follow-up

`scripts/audit_dit_libero_noise.py` reuses the **same saved clean observations**
and exact checkpoint from a completed audit. It requires bit-for-bit clean
action reproduction before accepting each pair, plus identical-input repeats
and hook/no-hook equality. No training or dataset rewrite occurs.

The five operators and severity tables are pinned to LIBERO-Plus tree
`4976dc30028e805ff8094b55501d532c48fec182`, env-wrapper blob
`be94797073ce1cc78b2f783495faf356ff19b306`. Test severities are 1, 5, 10
(all five families). Gaussian/zoom/fog/glass output fixtures were generated by
executing the pinned official functions and match byte-for-byte. Motion uses
the same ImageMagick 6 Q16 C operation used by Wand. System library versions
can affect motion output. No skimage/Wand Python installation is required.

Only top RGB changes, corresponding to upstream agentview-only noise. Both
wrist cameras, state, CaPE, prompt, GT prefix and sampler noise stay fixed.
The exported 224px letterbox is restored after corruption. Random patterns
are coupled across severities within each sample/family; all seeds and numeric
parameters are recorded. This is an adaptation to this model's three-camera
224px input, not an identical LIBERO/Panda benchmark. It measures offline
action/attention sensitivity, not closed-loop success or causal shortcuts.

Launch using the existing detached wrapper with
`ABC_AUDIT_SCRIPT=scripts/audit_dit_libero_noise.py`, supplying `--source-report`
and `--clip-cache-dir`. The wrapper preserves persistent log/PID/exit status and
isolates the process from terminal Ctrl+C. `scripts/render_dit_libero_noise.py`
renders raw RGB and composed attention for all cameras at each severity,
plus the strongest family severity sweep. Overview samples are the largest
action-response stress case in each domain. A single probability scale covers
every sample/camera/condition; per-panel relative plots are provided separately.
Neither claims the paper's unpublished exact color normalization or its chosen
Figure-4 sensor severity. Other six Figure-4 axes require separate scene or
language interventions and are not represented by these sensor corruptions.

## Rendered seven-axis follow-up

`scripts/audit_dit_scene_perturbations.py` implements separate controlled
initial-state snapshots at seeds 0/1/2 in the existing dishrack/YAM scene:

| Axis | Intervention | Comparability |
| --- | --- | --- |
| Camera | top local y rotation 10 degrees | Within published LIBERO-Plus C3 2–10 degree range |
| Layout | all three plates translated 5cm, first collision-free +/-x/y direction | O2 adaptation; exact Figure4 displacement unknown |
| Robot init | left/right joint1 +/-0.1 rad | Published 0.1–0.5 magnitude range; bimanual adaptation |
| Background | actual checker-material surface render, clean foreground restored by MuJoCo segmentation | B2 adaptation with explicitly recorded compositing; not LIBERO texture assets |
| Lighting | actual diffuse RGB .7/.2/.2 and direction .5/.5/-1 | L1/L2 adaptation; exact Figure4 light unknown |
| Language | same goal, common-sense rewrite | R2 adaptation; recorded exact prompt |
| Sensor | official Gaussian severity5, top only | Same operator/strength as sensor sweep |

Real rendered camera poses, intrinsics and state are read after every change;
CaPE uses the existing inference transformation and the checkpoint's original
mean. This evaluates rendered geometry, not a nominal-camera fallback for
training data. No dataset/calibration/checkpoint is modified. Tests use actual
CPU MuJoCo renders to verify reset/repeat, unchanged wrist RGB for top-camera
changes, unchanged non-geometric CaPE/state, foreground-preserving background
compositing, and absence of new penetrations for the chosen geometry changes.

These initial snapshots have no GT trajectory, so they use no RTC prefix and
measure positions0–14. Action deltas under camera/layout/robot changes are not
action errors: physically changed observations can require changed actions.
The saved plots use the same composed-attention computation and the same two
explicit color-scale definitions, but no absolute scale is claimed comparable
to LIT. Selection is the largest background action response among the three
seeds, disclosed as a stress case. No closed-loop success is measured.
