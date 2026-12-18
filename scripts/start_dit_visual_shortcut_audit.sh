#!/usr/bin/env bash
# Execute in a child bash. This runs inference only, on one available GPU.
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
CHECKPOINT="${1:?Usage: bash scripts/start_dit_visual_shortcut_audit.sh CHECKPOINT [audit options]}"
shift
PYTHON="${ABC_PYTHON:-$REPO/.venv/bin/python}"
AUDIT_SCRIPT="${ABC_AUDIT_SCRIPT:-scripts/audit_dit_visual_shortcuts.py}"
case "$AUDIT_SCRIPT" in
  scripts/audit_dit_visual_shortcuts.py|scripts/audit_dit_libero_noise.py|scripts/audit_dit_scene_perturbations.py) ;;
  *) echo 'Unsupported audit script.' >&2; exit 2 ;;
esac
[[ -s "$CHECKPOINT" && -x "$PYTHON" ]] || { echo 'Checkpoint or ABC Python missing.' >&2; exit 2; }
command -v setsid >/dev/null
if [[ -n "${AUDIT_OUTPUT_DIR:-}" ]]; then
  OUTPUT="$AUDIT_OUTPUT_DIR"
  mkdir -p "$OUTPUT"
  [[ -z "$(ls -A "$OUTPUT")" ]] || { echo 'AUDIT_OUTPUT_DIR must be empty.' >&2; exit 2; }
else
  OUTPUT="$(mktemp -d /data/dit_visual_shortcut_audit_$(TZ=Asia/Taipei date +%Y%m%d_%H%M%S)_XXXXXX)"
fi
OUTPUT="$(cd "$OUTPUT" && pwd)"
cat > "$OUTPUT/run.sh" <<'AUDIT'
#!/usr/bin/env bash
set -euo pipefail
REPO="$1"
PYTHON="$2"
CHECKPOINT="$3"
OUTPUT="$4"
AUDIT_SCRIPT="$5"
shift 5
trap 'rc=$?; printf "%s\n" "$rc" > "$OUTPUT/exit_code"; printf "\nAudit ended: exit_code=%s\n" "$rc"' EXIT
cd "$REPO"
export TMPDIR=/tmp PYTHONUNBUFFERED=1
"$PYTHON" "$AUDIT_SCRIPT" --checkpoint "$CHECKPOINT" --output-dir "$OUTPUT/report" "$@"
AUDIT
# Open the log in the submitting shell before publishing PID/OUTPUT. A
# background command's own redirection can otherwise race an immediate tail.
exec 3>"$OUTPUT/audit.log"
nohup setsid bash "$OUTPUT/run.sh" "$REPO" "$PYTHON" "$CHECKPOINT" "$OUTPUT" "$AUDIT_SCRIPT" "$@" >&3 2>&1 < /dev/null 3>&- &
PID=$!
exec 3>&-
printf '%s\n' "$PID" > "$OUTPUT/pid"
printf 'PID=%s\nOUTPUT=%s\nLOG=%s/audit.log\nREPORT=%s/report\n' "$PID" "$OUTPUT" "$OUTPUT" "$OUTPUT"
