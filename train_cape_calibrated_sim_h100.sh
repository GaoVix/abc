#!/usr/bin/env bash
# Four-H100 wrist-CaPE recipe with calibrated sim and explicitly requested real+sim noise40.
set -euo pipefail
SETUP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ABC_REPO="${ABC_REPO:?Set ABC_REPO to the existing ABC project directory}"
ABC_REPO="$(cd -- "$ABC_REPO" && pwd)"
export ABC_REPO
PYTHON_BIN="${PYTHON_BIN:-$ABC_REPO/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$ABC_REPO/.venv/bin/torchrun}"
STORAGE="${STORAGE:-/mnt/afs/L202500703/abc_storage}"
PACKAGE_ROOT="${PACKAGE_ROOT:-/data/abc_sim_ik_20261212/unpacked/abc_sim_ik_20261212}"
DATA_ROOT="${DATA_ROOT:-/data/abc_sim_ik_20261212/real_sim_cape_cache}"
REAL_CACHE="${REAL_CACHE:-$STORAGE/dishrack_xml_default_real_ik_raw_sim}"
SIM_CACHE="${SIM_CACHE:-$PACKAGE_ROOT/dataset}"
PRETRAINED_CKPT="${PRETRAINED_CKPT:-$ABC_REPO/cache/abc_dit_xl_200k_model.pt}"
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-/data/dit_cape_calibrated_sim_topavg_noise40_bs88_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)}"
RUNTIME_CACHE="${RUNTIME_CACHE:-/data/abc_sim_ik_20261212/runtime_cache}"
CLIP_CACHE_DIR="${CLIP_CACHE_DIR:-/root/.cache/clip}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 WANDB_MODE=online
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$RUNTIME_CACHE/xdg" HF_HOME="$RUNTIME_CACHE/huggingface"
export TORCH_HOME="$RUNTIME_CACHE/torch" TORCHINDUCTOR_CACHE_DIR="$RUNTIME_CACHE/inductor"
export TORCH_EXTENSIONS_DIR="$RUNTIME_CACHE/torch_extensions" CUDA_CACHE_PATH="$RUNTIME_CACHE/cuda"
export TRITON_CACHE_DIR="$RUNTIME_CACHE/triton" TMPDIR="$RUNTIME_CACHE/tmp"
export WANDB_DIR="$TRAIN_OUTPUT_DIR/wandb" WANDB_CACHE_DIR="$RUNTIME_CACHE/wandb_cache"
export WANDB_CONFIG_DIR="$RUNTIME_CACHE/wandb_config"
export PYTHONPATH="$ABC_REPO${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" - "$DATA_ROOT" "$TRAIN_OUTPUT_DIR" "$RUNTIME_CACHE" "$PACKAGE_ROOT" <<'PY'
from pathlib import Path
import sys
root=Path('/data').resolve()
for value in sys.argv[1:]:
    path=Path(value).expanduser().resolve()
    if root not in path.parents:raise SystemExit('New data/output/cache paths must be under /data: '+str(path))
output=Path(sys.argv[2])
if output.exists() and any(output.glob('*.pt*')):
    raise SystemExit('Choose a fresh output directory; existing checkpoints are preserved: '+str(output))
PY
mkdir -p "$TMPDIR"
cd "$ABC_REPO"

"$PYTHON_BIN" - "$DATA_ROOT" "$TRAIN_OUTPUT_DIR" "$PRETRAINED_CKPT" "$REAL_CACHE" "$SIM_CACHE" <<'PY'
import json,sys
from pathlib import Path
root,output,checkpoint,real,sim=map(Path,sys.argv[1:])
receipt=json.loads((root/'calibrated_sim_setup.json').read_text())
if receipt['stage']!='validated':raise SystemExit('Complete and validate camera/data preparation first')
if receipt['model_recipe']!=dict(gpus=4,batch_per_gpu=88,train_steps=100000,real_sim_weights=[.8,.2],cape_cameras=['left','right'],cape_reference='top_average',real_state_noise_snr=40):raise SystemExit('Recipe differs from the confirmed previous run')
old=Path(receipt['real_cache'])
if old==output or old in output.parents:raise SystemExit('Training output must be outside the readonly old real directory')
if not checkpoint.is_file():raise SystemExit('Existing parent checkpoint missing: '+str(checkpoint))
if not (root/'camera_average.json').is_file():raise SystemExit('Prepared new camera average missing')
# Check every split first. Reuse the completed content validation; no per-file rescan.
expected_counts=dict(train_real=2264,val_real=54,train_sim=3716,val_sim=202)
for split,expected in expected_counts.items():
    path=(real if split.endswith('_real') else sim)/split
    if not path.is_dir():raise SystemExit('Training split is not a directory: '+str(path))
    actual=sum(1 for p in path.iterdir() if p.name.startswith('episode_'))
    if actual!=expected:raise SystemExit(f'{split}: expected {expected} segments, found {actual}; {path}')
    print(f'PASS: {split}: {actual} segments; source={path}',flush=True)
print('Shared NEW camera mean: '+str(root/'camera_average.json'),flush=True)
print('Recipe: 4 x H100, batch88/GPU, real+sim noise40, 100k updates',flush=True)
PY

if [[ "${PREPARE_ONLY:-0}" == 1 ]]; then
  exit 0
fi

mkdir -p "$WANDB_DIR"

"$PYTHON_BIN" "$SETUP_ROOT/scripts/verify_existing_clip_assets.py" --cache-dir "$CLIP_CACHE_DIR"

"$PYTHON_BIN" - <<'PY'
import torch
if torch.cuda.device_count()<4:raise SystemExit('The confirmed recipe requires four visible GPUs')
print([torch.cuda.get_device_name(i) for i in range(4)])
PY
"$ABC_REPO/.venv/bin/wandb" login --host https://api.wandb.ai --verify

exec "$TORCHRUN_BIN" --standalone --nproc-per-node 4 train.py \
  --policy dit --load-pretrained --model.use-cape --model.cape-camera-keys left right \
  --model.cape-reference-frame top_average \
  --cache-root "$DATA_ROOT" --real-cache-root "$REAL_CACHE" --sim-cache-root "$SIM_CACHE" \
  --output-dir "$TRAIN_OUTPUT_DIR" \
  --pretrained-ckpt-name "$PRETRAINED_CKPT" \
  --clip.cache-dir "$CLIP_CACHE_DIR" \
  --mixture-preset load_the_plates_into_the_dish_rack --flow.state-noise-snr 40 --flow.state-noise-sim \
  --batch-size 88 --num-workers 16 --train-steps 100000 \
  --log-every 5 --log-wandb --wandb-project abc-dishrack \
  --val-every 1000 --ckpt-every 30000
