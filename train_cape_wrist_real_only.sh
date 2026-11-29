#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
export DATA_ROOT="${DATA_ROOT:-$STORAGE/dishrack_xml_default_real_ik_raw_sim}"
export SOURCE_ROOT="${SOURCE_ROOT:-$STORAGE/dishrack_original_1261}"
export PRETRAINED_CKPT="${PRETRAINED_CKPT:-$REPO/cache/abc_dit_xl_200k_model.pt}"
REFERENCE_CHECKPOINT="${REFERENCE_CHECKPOINT:-$STORAGE/output/dit_three_stage_filtered_cape_wrists_topavg_noise40_bs88_20261117_185058/100000.pt}"
export TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-/data/dit_three_stage_filtered_cape_wrists_topavg_noise40_real_only_bs88_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)}"
export MIXTURE_PRESET=load_the_plates_into_the_dish_rack_real_only
export BATCH_SIZE=88 SKIP_CAMERA_PREPARE=1 PROBE_BATCH_SIZE=0 PREPARE_ONLY=0
unset TIMEOFFSET_CASE TIMEOFFSET_SAMPLING_METHOD WANDB_RUN_ID WANDB_RESUME

# Keep the original geometry reference. The 100k checkpoint is consulted only
# for verification; starting weights still come from the official 200k parent.
"$REPO/.venv/bin/python" - "$DATA_ROOT" "$REFERENCE_CHECKPOINT" <<'PY'
from pathlib import Path
import sys
import numpy as np
import torch

from abc_minimal.camera_parameters import load_camera_average
from abc_minimal.cape import validate_cape_checkpoint

root, reference = Path(sys.argv[1]), Path(sys.argv[2])
if (root / "timeoffset_experiment.json").exists():
    raise SystemExit("Use the original no-time-offset wrist-CaPE dataset")
if not reference.is_file():
    raise SystemExit(f"Original wrist-CaPE reference checkpoint not found: {reference}")
ckpt = torch.load(reference, map_location="cpu", mmap=True, weights_only=False)
assert ckpt["global_step"] == 100000
assert ckpt["model_config"]["use_cape"]
validate_cape_checkpoint(ckpt, ("left", "right"), "top_average")
mean = load_camera_average(root / "camera_average.json", camera_keys=("left", "right"), reference_frame="top")
np.testing.assert_array_equal(mean, np.asarray(ckpt["camera_average_pose"], dtype=np.float64),
                              err_msg="Prepared mean differs from the original wrist-CaPE checkpoint; do not regenerate it")
print("Original wrist-CaPE mean verified; reusing existing camera parameters and filtered IK data.")
print("Training: real=100%, sim=0%; validation: val_real and val_sim unchanged.")
PY

exec bash "$REPO/train_cape_wrist_noise.sh"
