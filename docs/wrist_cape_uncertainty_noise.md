# Wrist CaPE with sequence-specific joint uncertainty

This run branches from the no-time-offset wrist-only CaPE MAIN recipe
(`dit_three_stage_filtered_cape_wrists_topavg_noise40_bs88_20261117_185058`).
It uses the same filtered three-stage real IK data, original sim joints/XML
geometry, saved top-average wrist reference, official 200k starting weights,
80:20 real/sim mixture, four GPUs, batch 88 per GPU, 100k optimizer updates,
AdamW settings, augmentations, normalization, validation and checkpoint schedule.
No camera preparation, mean recomputation or batch probe runs.

Only the real training input noise scale changes:

```
old: sigma(sequence, joint) = full_sequence_joint_std * 0.01
new: sigma(sequence, joint) = median_std_deg(sequence, joint) * pi / 180
input_joint = clean_retargeted_joint + Normal(0, sigma**2)
```

The new scale is taken directly from the user's uncertainty estimate for the
corresponding source sequence and named joint. There is no extra 0.01 factor,
variance square root, normalization-space interpretation or new IK computation.
The uncertainty is applied as an augmentation to the retargeted input joints;
this does not propagate an uncertainty covariance through IK.

Every retained segment uses `sequence_ik.source_episode` to look up its original
UUID. All segments of the same sequence share its twelve sigmas. Each sampled
input draws independent zero-mean Gaussian perturbations, using the existing
private noise RNG. Left/right grippers, action targets, sim inputs, validation
and physical camera geometry remain clean. State masking stays at 10%.
Missing, duplicate, negative or nonfinite uncertainty entries fail explicitly;
there is no fallback to 40 dB noise.

The versioned CSV is an exact copy of
`/home/ps/Documents/projects/Align-Camera/output/abc_real_uncertainty_sequence_medians_max30deg/sequence_medians.csv`:

- 1261 unique source sequences, matching the accepted real calibration inventory.
- Joint names: left_joint1..6, then right_joint1..6.
- Values are medians of per-state standard deviations, measured in degrees.
- CSV SHA256: `afe42a0686996ea458f0fe11e4336e362a781eb1fee011e2dcac5b78dd443c78`.
- The upstream max30deg filter affects uncertainty estimation; Gaussian draws
  are not clipped at 30 degrees.

The original CSV and its upstream summary are shipped through GitHub. The
launcher snapshots them into each fresh `/data` output for reproducibility.
It pins MAIN data/noise settings rather than inheriting the calibrated-sim
ablation's source roots or sim-noise switch.

Run `bash train_cape_wrist_uncertainty.sh` on the four-GPU node after pulling
the reviewed commit. It uses `nohup setsid`, persistent `train.log`, `pid` and
`exit_code`, and a lock against duplicate uncertainty jobs. Authentication
should be checked separately in the interactive terminal first. Interrupting
`tail` or closing the terminal does not share the training session.
