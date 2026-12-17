# Paired full-evaluation comparison and fixed-alpha follow-up

The existing 100-world job remains unchanged. Three detached CPU controllers
wait for its successful exit, native 100-world summary, and final scene,
strict-policy and continuous-memory audit. They then compare each world against
its already completed raw-simulation evaluation. A failed job or partial summary
never becomes an evaluation failure or a blending endpoint.

`comparison.json` and two CSVs contain success rates, final/peak reward, mean
logged chunk reward, success-only completion times, completion-or-timeout times,
and completion times on the paired subset where both domains succeeded. All
completion times use the recorded physics clock. Wall time is kept separate.
Native successful final chunks have no logged chunk metric, so mean logged
reward is explicitly a snapshot statistic, not per-action reward AUC.

The regression list contains every raw-success/RobotDLSS-failure pair. Selection
minimizes RobotDLSS peak reward, then mean logged reward, then raw completion
time. The selected pair's two endpoints are reused without further inference.
The original checkpoint, scene, policy seed, inference flags, RTC, shadows,
camera conversion before Pillow resize, and official per-episode memory remain.
Blending is the existing probe's mixture of independently Pillow-resized uint8
RGB branches. Official memory receives unmixed converted outputs.

Nine fixed sim-RGB weights are distributed over three nodes: 0.25%, 0.75%,
1.5625%, 3.125%, 6.25%, 12.5%, 25%, 50%, and 75%. Two additional local refinement
points follow. Refinement avoids weights below `0.5/255`, which guarantee no
uint8 pixel change. This analytical bound is not inserted as a measured point.
The final bracket is a set of tested outcomes, not a monotonic success boundary.
Every new case verifies the actual saved mixture pixels, policy flags, memory
chain, and official conversion geometry; it produces and checks a before/after
video. All initial state/RGB hashes are also compared across the completed cases.

Deployment extracts only this new control package and its test from the reviewed
Git commit into a separate control directory. Set `PYTHONPATH` to that directory
followed by the existing `/data/abc_alpha_world69_20261216/source`. The GPU probe
continues running from that original checkout and existing environment. Do not
edit the running job's checkout, reinstall packages, or restart its evaluation.

Each detached worker runs:

```bash
python -u -m robotdlss_eval_followup.followup \
  --root /data/abc_dlss_post100_20261218 \
  --full-root /data/abc_dlss_full100_pseed1412186067_20261217 \
  --group coordinator
```

The other two groups are `node_a` and `node_b`. Use a new session, closed stdin,
persistent stdout/stderr logs, and a unique submission claim for each. The
controllers never terminate other processes and wait for an idle GPU before
each new case. Completed cases cannot be overwritten or submitted twice.
