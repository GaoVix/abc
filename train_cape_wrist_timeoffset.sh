#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"
export TIMEOFFSET_CASE="${1:-${TIMEOFFSET_CASE:-}}"
case "$TIMEOFFSET_CASE" in
  both|state_only) ;;
  *) echo 'Usage: bash train_cape_wrist_timeoffset.sh both|state_only' >&2; exit 1 ;;
esac
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
DATA_PAIR_ROOT="${DATA_PAIR_ROOT:-$STORAGE/dishrack_cape_timeoffset_pair}"
IK_WORK_DIR="${IK_WORK_DIR:-$STORAGE/cape_timeoffset_ik_results}"
export DATA_ROOT="$DATA_PAIR_ROOT/$TIMEOFFSET_CASE"
export SOURCE_ROOT="$IK_WORK_DIR/aligned/$TIMEOFFSET_CASE"
export BATCH_SIZE=88 SKIP_CAMERA_PREPARE=1 PROBE_BATCH_SIZE=0
export TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-$STORAGE/output/dit_cape_wrists_topavg_noise40_timeoffset_${TIMEOFFSET_CASE}_bs88_$(date +%Y%m%d_%H%M%S)}"

"$REPO/.venv/bin/python" - "$DATA_PAIR_ROOT" "${TIMEOFFSET_SAMPLING_METHOD:-cubic}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
sampling = sys.argv[2]
markers = []
for case in ("both", "state_only"):
    path = root / case
    marker = json.loads((path / "timeoffset_experiment.json").read_text())
    assert marker["case"] == case and marker["status"] == "complete", marker
    assert marker["time_basis"] == "official_30hz_grid", marker
    assert marker.get("sampling_method", "cubic") == sampling, "Dataset temporal sampling differs from the launcher"
    if sampling == "official_causal":
        assert marker["interpolation"] == "none" and marker["unshifted_actions_match_official"], marker
    assert marker["scope"] == "full" and marker["real_sequences"] == 1261 and marker["sim_sequences"] == 3253, marker
    assert marker["paired_state_and_rgb_verified"], marker
    assert marker["cape_camera_keys"] == ["left", "right"] and marker["camera_reference_frame"] == "top_average", marker
    assert hashlib.sha256((path / "camera_average.json").read_bytes()).hexdigest() == marker["camera_average_sha256"]
    markers.append(marker)
for key in ("common_intervals_sha256", "camera_average_sha256", "calibration_sha256", "usable_chunks"):
    assert markers[0][key] == markers[1][key], key
print(f"Paired time-offset datasets verified: sampling={sampling}, official fixed 30 Hz grid; wrist-only CaPE, 40 dB noise, BS88 x 4, 100k updates.")
PY

# Reuse the previous wrist-only training command and optimizer settings exactly.
exec bash "$REPO/train_cape_wrist_noise.sh"
