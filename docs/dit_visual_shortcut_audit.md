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
