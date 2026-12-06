#!/usr/bin/env bash
# Baseline benchmark: run llama-bench on each GGUF while logging tegrastats.
# Usage: scripts/bench_baseline.sh   (no sudo; does not touch power mode / fan)
set -u
ROOT=$HOME/memo
BENCH=$ROOT/llama.cpp/build/bin/llama-bench
export LD_LIBRARY_PATH=$ROOT/cuda/toolkit/lib:${LD_LIBRARY_PATH:-}
OUT=$ROOT/results/raw
mkdir -p "$OUT"

MODELS=(
  "F16    qwen2.5-1.5b-instruct-fp16.gguf"
  "Q8_0   qwen2.5-1.5b-instruct-q8_0.gguf"
  "Q4_K_M qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
# llama-bench settings: all layers on GPU, 512-token prompt, 128 generated tokens, 5 repetitions
ARGS=(-ngl 99 -p 512 -n 128 -r 5 -o json)

tj() { for z in /sys/class/thermal/thermal_zone*; do [ "$(cat $z/type)" = tj-thermal ] && awk '{printf "%.1f\n",$1/1000}' $z/temp; done; }

cooldown() {  # wait until TJ <= 50 C (max 5 min), then 10 s settle
  for i in $(seq 1 60); do t=$(tj); awk -v t="$t" 'BEGIN{exit !(t<=50.0)}' && break; sleep 5; done
  sleep 10
}

for entry in "${MODELS[@]}"; do
  set -- $entry; P=$1; F=$2; M=$ROOT/models/$F
  echo "== $P ($F)"
  cooldown
  {
    echo "precision=$P"
    echo "file=$F"
    echo "size_bytes=$(stat -c %s "$M")"
    echo "power_mode=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')"
    echo "tj_start_c=$(tj)"
    echo "start=$(date -Is)"
  } > "$OUT/$P.meta"
  # idle sample (5 s) before the run, for a memory/power baseline
  tegrastats --interval 200 > "$OUT/$P.idle.tegrastats" 2>&1 & TP=$!; sleep 5; kill $TP; wait $TP 2>/dev/null
  tegrastats --interval 200 > "$OUT/$P.tegrastats" 2>&1 & TP=$!
  sleep 1
  "$BENCH" -m "$M" "${ARGS[@]}" > "$OUT/$P.json" 2> "$OUT/$P.stderr"
  echo "bench_exit=$?" >> "$OUT/$P.meta"
  sleep 1
  kill $TP; wait $TP 2>/dev/null
  { echo "end=$(date -Is)"; echo "tj_end_c=$(tj)"; \
    echo "power_mode_end=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')"; } >> "$OUT/$P.meta"
done
python3 "$ROOT/scripts/summarize_baseline.py"
