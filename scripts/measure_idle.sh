#!/usr/bin/env bash
# Idle measurement: record memory, power and temperature with nothing else running.
#
# Usage: scripts/measure_idle.sh [OUT_DIR] [SECONDS]
#   OUT_DIR  where to write idle.tegrastats / idle.meta   (default: results/raw/idle-<timestamp>)
#   SECONDS  duration                                     (default: 60)
#
# No sudo needed. Does not change power mode, fan, or swap.
# Why: the idle numbers are the baseline that model memory and power are compared against
# (model memory = peak RAM during the benchmark minus idle RAM).
set -u
ROOT=$HOME/memo
OUT=${1:-$ROOT/results/raw/idle-$(date +%Y%m%d-%H%M%S)}
SECS=${2:-60}
INTERVAL_MS=200
mkdir -p "$OUT"

tj() { for z in /sys/class/thermal/thermal_zone*; do [ "$(cat "$z/type")" = tj-thermal ] && awk '{printf "%.1f\n",$1/1000}' "$z/temp"; done; }
power_mode() { nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //'; }

if ! command -v tegrastats >/dev/null; then echo "ERROR: tegrastats not found" >&2; exit 1; fi

# Warn (do not abort) if the system is not quiet.
load1=$(cut -d' ' -f1 /proc/loadavg)
if awk -v l="$load1" 'BEGIN{exit !(l>1.0)}'; then
  echo "WARNING: 1-min load average is $load1 (> 1.0). Something else may be running; idle numbers will be inflated." >&2
fi
if pgrep -x 'llama-bench|llama-cli|llama-server|cmake|nvcc|cc1plus' >/dev/null; then
  echo "WARNING: a llama.cpp or compiler process is running:" >&2
  pgrep -ax 'llama-bench|llama-cli|llama-server|cmake|nvcc|cc1plus' >&2
fi

{
  echo "power_mode=$(power_mode)"
  echo "duration_s=$SECS"
  echo "interval_ms=$INTERVAL_MS"
  echo "loadavg_start=$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "swap_used_kb=$(awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{print t-f}' /proc/meminfo)"
  echo "tj_start_c=$(tj)"
  echo "start=$(date -Is)"
} > "$OUT/idle.meta"

echo "Measuring idle for ${SECS}s (power mode: $(power_mode)) -> $OUT/idle.tegrastats"
tegrastats --interval $INTERVAL_MS > "$OUT/idle.tegrastats" 2>&1 &
TP=$!
sleep "$SECS"
kill "$TP" 2>/dev/null; wait "$TP" 2>/dev/null

{
  echo "end=$(date -Is)"
  echo "tj_end_c=$(tj)"
  echo "loadavg_end=$(cut -d' ' -f1-3 /proc/loadavg)"
  echo "power_mode_end=$(power_mode)"
} >> "$OUT/idle.meta"

# Summary (median RAM, mean/max VDD_IN, max TJ, max GPU load). Python is used
# because the system awk is mawk (no asort).
python3 - "$OUT/idle.tegrastats" <<'PY' | tee -a "$OUT/idle.meta"
import re, statistics, sys
ram, vin, tj, gpu = [], [], [], []
for line in open(sys.argv[1]):
    for rx, lst in ((r"RAM (\d+)/", ram), (r"VDD_IN (\d+)mW", vin), (r"tj@([\d.]+)C", tj), (r"GR3D_FREQ (\d+)%", gpu)):
        m = re.search(rx, line)
        if m:
            lst.append(float(m.group(1)))
if not ram:
    print("ERROR: no tegrastats samples recorded", file=sys.stderr); sys.exit(1)
print(f"samples={len(ram)}")
print(f"idle_ram_mb_median={statistics.median(ram):.0f}")
print(f"idle_vdd_in_w_mean={statistics.mean(vin)/1000:.2f}")
print(f"idle_vdd_in_w_max={max(vin)/1000:.2f}")
print(f"idle_tj_max_c={max(tj):.1f}")
print(f"idle_gpu_load_max_pct={max(gpu):.0f}")
if max(gpu) > 10:
    print(f"WARNING: GPU load reached {max(gpu):.0f}% during idle measurement", file=sys.stderr)
PY
