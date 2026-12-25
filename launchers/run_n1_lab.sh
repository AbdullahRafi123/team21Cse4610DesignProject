#!/usr/bin/env bash
# N1 gate (f) tuning grid on the lab PC (RTX 3090, i9-12900K).
# 1. Smoke test: times two rounds at N = 1000 under a few parallelism settings.
# 2. Runs all 48 tuning runs with the fastest one, then applies the gate (f) rule.
# Safe to rerun after a stop: finished runs and the chosen setting are reused.
#   bash launchers/run_n1_lab.sh           # everything
#   bash launchers/run_n1_lab.sh bench     # timing only
set -euo pipefail

MODE="${1:-all}"
VENV="${VENV_DIR:-$HOME/.venvs/lightdp-flower-gpu}"
MAX_HOURS="${MAX_HOURS:-48}"            # stop before the grid if it would take longer
BENCH_ID="20261225T_n1_lab_speed"
GRID_ID="20261212T_n1_gate_f_tuning_lab_v1"
STATE="$HOME/.n1_lab_v1"                # chosen setting and console logs

cd "$(git rev-parse --show-toplevel)"
source "$VENV/bin/activate"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$STATE"
exec 9>"$STATE/lock"
flock -n 9 || { echo "Another copy of this script is already running."; exit 1; }
python -c 'import torch; assert torch.cuda.is_available(), "CUDA not available"; print(torch.cuda.get_device_name(0))'

# Keep the PC awake while this runs, where the system allows it.
AWAKE=()
if command -v systemd-inhibit >/dev/null && systemd-inhibit --what=sleep:idle true 2>/dev/null; then
  AWAKE=(systemd-inhibit --what=sleep:idle --why="N1 tuning grid")
fi

flags_for() {
  case "$1" in
    gpu10) echo "--device cuda --gpu --gpu-fraction 0.1 --num-cpus 1" ;;
    gpu20) echo "--device cuda --gpu --gpu-fraction 0.05 --num-cpus 1" ;;
    cpu12) echo "--device cpu --num-cpus 2" ;;
    *) echo "unknown setting: $1" >&2; return 1 ;;
  esac
}

sweep() {  # sweep <spec> <run-id> <setting>
  # shellcheck disable=SC2046
  "${AWAKE[@]}" python scripts/run_sweep.py --spec "$1" --sweep-run-id "$2" \
    --backend simulation $(flags_for "$3") 9>&-
}

# Seconds from the end of round 1 to the end of round 2 (features are cached by then).
round_seconds() {
  python - "$1" <<'PY'
import glob, re, sys
from datetime import datetime
logs = glob.glob(f"results/experiments/*/{sys.argv[1]}_*/training.log")
ends = {}
for line in open(logs[0], encoding="utf-8") if logs else ():
    m = re.match(r"(\S+) \[[^\]]+\] round=(\d+) ", line)
    if m:
        ends[int(m[2])] = datetime.fromisoformat(m[1])
if not {1, 2} <= ends.keys():
    sys.exit("round 2 did not finish")
print(round((ends[2] - ends[1]).total_seconds()))
PY
}

if [[ ! -s "$STATE/setting" ]]; then
  SPEC="$STATE/n1_lab_speed.toml"
  sed 's/^rounds = 1$/rounds = 2/' configs/sweeps/n1_cost_pilot.toml > "$SPEC"
  grep -q '^rounds = 2$' "$SPEC"
  : > "$STATE/timings"
  for s in gpu10 gpu20 cpu12; do
    echo "=== Timing $s (smoke test) ==="
    if sweep "$SPEC" "${BENCH_ID}_$s" "$s" > "$STATE/bench_$s.log" 2>&1 \
        && sec="$(round_seconds "${BENCH_ID}_$s")"; then
      echo "$sec $s" | tee -a "$STATE/timings"
    else
      echo "$s failed; skipped. See $STATE/bench_$s.log"
    fi
  done
  [[ -s "$STATE/timings" ]] || { echo "Every setting failed."; exit 1; }
  sort -n "$STATE/timings" | head -1 > "$STATE/setting"
fi

read -r SEC SETTING < "$STATE/setting"
# 24 runs at N = 1000 plus 24 at N = 300 (about 0.3 of the cost), 32 rounds each.
HOURS=$(( (SEC * 32 * 312 / 10 + 3599) / 3600 ))
echo "Fastest: $SETTING at ${SEC}s per round. Estimated grid time: about ${HOURS} h."
[[ "$MODE" == bench ]] && exit 0
if (( HOURS > MAX_HOURS )); then
  echo "Over ${MAX_HOURS} h, so the grid was not started. To run it anyway: MAX_HOURS=$HOURS bash $0"
  exit 2
fi

echo "=== 48-run grid with $SETTING. Log: $STATE/grid.log ==="
if ! sweep configs/sweeps/n1_gate_f_tuning.toml "$GRID_ID" "$SETTING" >> "$STATE/grid.log" 2>&1; then
  tail -20 "$STATE/grid.log"
  echo "The grid stopped early. Run this script again to continue."
  exit 1
fi
python scripts/n1_gate_f_select.py "results/sweeps/$GRID_ID"
echo "Done: results/sweeps/$GRID_ID/n1_gate_f.md"
