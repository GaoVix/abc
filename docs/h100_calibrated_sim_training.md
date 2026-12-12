# Calibrated sim training on four H100s

The background wrapper calls the ORIGINAL `train_cape_wrist_noise.sh` in the
existing ABC environment. Only the prepared data roots and sim-noise opt-in are
passed in; there is no separate training implementation:

```bash
bash scripts/start_h100_sim_train_20261212.sh
```

The default data locations are:

| Input | Location |
| --- | --- |
| Processed real, train and validation | `/mnt/afs/L202500703/abc_storage/dishrack_xml_default_real_ik_raw_sim` |
| Processed sim, train and validation | `/data/abc_sim_ik_20261212/unpacked/abc_sim_ik_20261212/dataset` |
| Shared new camera mean | `/data/abc_sim_ik_20261212/real_sim_cape_cache/camera_average.json` |
| Existing CLIP cache | `/root/.cache/clip` |

Both sim splits read the unpacked physical dataset, bypassing the prepared cache's
split links. Real reads the existing real cache directly. All four splits retain
the shared new camera mean. No data preparation or mean recomputation runs here.

The formal recipe remains four GPUs, batch 88 per GPU, 100000 updates, real/sim
sampling 0.8/0.2, wrist CaPE in `top_average`, the existing parent checkpoint,
and 40 dB input-state noise for both training domains. Noise uses each complete
source IK trajectory's finite-row standard deviation; grippers, action labels,
validation and CaPE geometry remain clean.

Startup checks the four split directories and segment counts (real 2264/54,
sim 3716/202). It reuses completed data preparation rather than scanning every
file again. The training loader retains its state/provenance and CaPE checks.

The launcher uses `nohup setsid` to run in a separate session/process group,
so terminal Ctrl+C goes to the log viewer rather than torchrun. It uses an
exclusive lock, a fresh output directory,
`train.log`, `pid` and `exit_code`. Submission does not mean optimizer steps have
started. Inspect the latest submission with:

```bash
tail -n 80 -f "$(cat /data/abc_sim_ik_20261212/latest_training_submission.txt)/train.log"
```

Execute scripts with `bash`; do not source them into the interactive web terminal.
Code changes are distributed through GitHub. No setup archive is required.

The previous wrapper unnecessarily moved XDG/Hugging Face/Torch/Inductor/Triton/
CUDA extension/CUDA driver/W&B caches into `/data/.../runtime_cache`. Those
overrides have been removed. Compiler caches use the original node defaults
(Inductor/Triton under `/tmp`); `TMPDIR=/tmp` keeps worker IPC local. Logs and
checkpoints still go to the fresh `/data` output directory. `torch.compile`,
the model, training loop and optimizer are unchanged.

Before the next formal submission, verify the exact H100 compiler/runtime:

```bash
TMPDIR=/tmp .venv/bin/torchrun --standalone --nproc-per-node 4 \
  scripts/check_h100_compile_runtime.py
```

This small compatibility check loads no dataset, model or checkpoint and runs no
optimizer. It checks all four GPUs compiling forward/backward kernels against
the actual node-local cache, plus Unix-socket IPC. All four PASS lines and a zero
exit status are required before formal training. It is not a completed DiT
training step and does not justify claiming the formal job is running.
