#!/usr/bin/env bash
# Official baseline benchmark. One command does everything:
#   1. check the power mode, and abort unless it is MAXN_SUPER
#   2. 60 s idle measurement (scripts/measure_idle.sh)
#   3. llama-bench on F16, Q8_0 and Q4_K_M, with tegrastats logging power, memory and temperature
#   4. write the MAXN_SUPER section of results/baseline.md (scripts/summarize_baseline.py)
#
# Usage: scripts/bench_baseline.sh
# No sudo. Does not change power mode, fan, or swap.
set -u
ROOT=$HOME/memo
REQUIRED_MODE=MAXN_SUPER
BENCH=$ROOT/llama.cpp/build/bin/llama-bench
OUT=$ROOT/results/raw/$REQUIRED_MODE
IDLE_SECS=60

MODELS=(
  "F16    qwen2.5-1.5b-instruct-fp16.gguf"
  "Q8_0   qwen2.5-1.5b-instruct-q8_0.gguf"
  "Q4_K_M qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
# llama-bench settings: all layers on GPU, 512-token prompt, 128 generated tokens, 5 repetitions
ARGS=(-ngl 99 -p 512 -n 128 -r 5 -o json)

tj() { for z in /sys/class/thermal/thermal_zone*; do [ "$(cat "$z/type")" = tj-thermal ] && awk '{printf "%.1f\n",$1/1000}' "$z/temp"; done; }
power_mode() { nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //'; }
die() { echo; echo "ABORT: $*" >&2; exit 1; }

# ---- 1. Pre-flight checks ------------------------------------------------------------------
MODE=$(power_mode)
echo "Current power mode: ${MODE:-<unknown>}"
if [ "$MODE" != "$REQUIRED_MODE" ]; then
  die "power mode is '${MODE:-unknown}', but official measurements require $REQUIRED_MODE.
       Switch with:  sudo nvpmodel -m 2   (check with: nvpmodel -q), then re-run this script.
       Nothing was measured."
fi
[ -x "$BENCH" ] || die "llama-bench not found at $BENCH (build llama.cpp first)."
for entry in "${MODELS[@]}"; do
  set -- $entry; [ -f "$ROOT/models/$2" ] || die "model file missing: $ROOT/models/$2"
done
swap_kb=$(awk '/SwapTotal/{print $2}' /proc/meminfo)
[ "$swap_kb" -gt 0 ] && echo "WARNING: swap is enabled (${swap_kb} kB). Swap use can distort latency; see CLAUDE.md." >&2
echo "Pre-flight OK: mode=$MODE, TJ=$(tj) °C, swap=${swap_kb} kB"

cooldown() {  # wait until TJ <= 50 C (max 5 min), then 10 s settle
  for _ in $(seq 1 60); do awk -v t="$(tj)" 'BEGIN{exit !(t<=50.0)}' && break; sleep 5; done
  sleep 10
}

# Start from a clean raw directory for this mode, keeping the previous run as a backup
if [ -d "$OUT" ]; then mv "$OUT" "$OUT.prev-$(date +%Y%m%d-%H%M%S)"; fi
mkdir -p "$OUT"

# ---- 2. Idle measurement -------------------------------------------------------------------
echo; echo "== Idle measurement (${IDLE_SECS}s). Please keep the board otherwise idle."
# Wait (max 5 min) for the 1-min load average to drop to <= 1.0, e.g. right after a build.
# The first MAXN_SUPER run started at load 1.19 and measure_idle.sh warned about it.
for _ in $(seq 1 60); do awk -v l="$(cut -d' ' -f1 /proc/loadavg)" 'BEGIN{exit !(l<=1.0)}' && break; sleep 5; done
cooldown
bash "$ROOT/scripts/measure_idle.sh" "$OUT" "$IDLE_SECS" || die "idle measurement failed"

# ---- 3. Benchmarks -------------------------------------------------------------------------
for entry in "${MODELS[@]}"; do
  set -- $entry; P=$1; F=$2; M=$ROOT/models/$F
  echo; echo "== $P ($F)"
  cooldown
  NOW_MODE=$(power_mode)
  [ "$NOW_MODE" = "$REQUIRED_MODE" ] || die "power mode changed to '$NOW_MODE' before $P; results so far are in $OUT"
  {
    echo "precision=$P"
    echo "file=$F"
    echo "size_bytes=$(stat -c %s "$M")"
    echo "power_mode=$NOW_MODE"
    echo "tj_start_c=$(tj)"
    echo "start=$(date -Is)"
  } > "$OUT/$P.meta"
  tegrastats --interval 200 > "$OUT/$P.tegrastats" 2>&1 & TP=$!
  sleep 1
  "$BENCH" -m "$M" "${ARGS[@]}" > "$OUT/$P.json" 2> "$OUT/$P.stderr" & BP=$!
  # Per-process memory: on Jetson, CUDA buffers live in shared DRAM and are counted in the
  # process RSS, so llama-bench's peak RSS (VmHWM) is the model's own footprint (weights,
  # KV cache, compute buffers, CUDA context). This replaces "peak - idle" from tegrastats,
  # which other processes and page-cache reclaim can distort. Also track the lowest
  # MemAvailable, i.e. how much headroom the rest of the system had left.
  hwm=0; avail_min=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  while kill -0 "$BP" 2>/dev/null; do
    h=$(awk '/VmHWM/{print $2}' "/proc/$BP/status" 2>/dev/null); [ -n "$h" ] && [ "$h" -gt "$hwm" ] && hwm=$h
    a=$(awk '/MemAvailable/{print $2}' /proc/meminfo); [ "$a" -lt "$avail_min" ] && avail_min=$a
    sleep 0.2
  done
  wait "$BP"; rc=$?
  sleep 1
  kill "$TP" 2>/dev/null; wait "$TP" 2>/dev/null
  {
    echo "bench_exit=$rc"
    echo "proc_peak_rss_kb=$hwm"
    echo "mem_available_min_kb=$avail_min"
    echo "end=$(date -Is)"
    echo "tj_end_c=$(tj)"
    echo "power_mode_end=$(power_mode)"
  } >> "$OUT/$P.meta"
  [ "$rc" -eq 0 ] || echo "WARNING: llama-bench exited with $rc for $P (see $OUT/$P.stderr)" >&2
done

# ---- 4. Summary ----------------------------------------------------------------------------
echo
python3 "$ROOT/scripts/summarize_baseline.py" "$OUT" "$REQUIRED_MODE"
