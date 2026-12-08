#!/usr/bin/env bash
# Start or stop the two llama.cpp servers the RAG pipeline needs.
#
# Usage: scripts/rag_servers.sh start [CHAT_MODEL_FILE]   (default: qwen2.5-1.5b-instruct-q4_k_m.gguf)
#        CHAT_CTX=32768 EMBED=0 scripts/rag_servers.sh start  (chat server only, full 32k context: long-context runs)
#        scripts/rag_servers.sh stop
#        scripts/rag_servers.sh status
#
#   embedding server: Qwen3-Embedding-0.6B Q8_0 on 127.0.0.1:8081 (turns text into vectors)
#   chat server:      Qwen2.5-1.5B-Instruct    on 127.0.0.1:8080 (writes answers)
# Both fully on the GPU. Logs and PIDs go to results/raw/rag-servers/ (git-ignored).
# No sudo. Does not change power mode, fan, or swap.
set -u
ROOT=$HOME/memo
BIN=$ROOT/llama.cpp/build/bin/llama-server
RUN=$ROOT/results/raw/rag-servers
EMBED_MODEL=$ROOT/models/Qwen3-Embedding-0.6B-Q8_0.gguf
CHAT_MODEL=$ROOT/models/${2:-qwen2.5-1.5b-instruct-q4_k_m.gguf}
mkdir -p "$RUN"

wait_ready() {  # $1 port; waits up to 120 s for /health
  for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$1/health" >/dev/null && return 0; sleep 1; done
  return 1
}

case "${1:-}" in
start)
  CHAT_CTX=${CHAT_CTX:-4096}; EMBED=${EMBED:-1}
  for f in "$BIN" "$EMBED_MODEL" "$CHAT_MODEL"; do [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }; done
  # Qwen3-Embedding uses the last token's hidden state as the sentence vector (--pooling last).
  # -ub/-b 1024 so a whole chunk (~350 tokens) fits in one batch. Context 4096 split across 4 parallel slots.
  # (The first version used -c 8192 -ub 2048, which cost 2.16 GiB RSS instead of 1.66 GiB for no benefit.)
  # --cache-ram 0: llama-server by default keeps up to 8 GiB of old prompts in RAM ("prompt cache").
  # On this 7.2 GiB board that grew until the kernel OOM-killed the chat server on 2026-12-08.
  if [ "$EMBED" = 1 ]; then
    nohup "$BIN" -m "$EMBED_MODEL" --embedding --pooling last -ngl 99 --cache-ram 0 -c 4096 -np 4 -b 1024 -ub 1024 \
      --host 127.0.0.1 --port 8081 > "$RUN/embed.log" 2>&1 &
    echo $! > "$RUN/embed.pid"
  fi
  # Chat: one slot. 4096-token context is plenty for RAG (4 chunks of ~250 words); 32768 for long-context runs.
  # Flash attention on: it saves memory and time at long context.
  nohup "$BIN" -m "$CHAT_MODEL" -ngl 99 -c "$CHAT_CTX" -np 1 -fa on --cache-ram 0 \
    --host 127.0.0.1 --port 8080 > "$RUN/chat.log" 2>&1 & echo $! > "$RUN/chat.pid"
  [ "$EMBED" = 1 ] && { wait_ready 8081 && echo "embedding server ready (pid $(cat "$RUN/embed.pid"))" || { echo "embedding server failed, see $RUN/embed.log" >&2; exit 1; }; }
  wait_ready 8080 && echo "chat server ready (pid $(cat "$RUN/chat.pid"), $(basename "$CHAT_MODEL"), context $CHAT_CTX)" || { echo "chat server failed, see $RUN/chat.log" >&2; exit 1; }
  ;;
stop)
  for n in embed chat; do
    [ -f "$RUN/$n.pid" ] && kill "$(cat "$RUN/$n.pid")" 2>/dev/null && echo "stopped $n"
    rm -f "$RUN/$n.pid"
  done
  ;;
status)
  for n in embed chat; do
    p=$(cat "$RUN/$n.pid" 2>/dev/null); if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
      echo "$n: running (pid $p, RSS $(awk '/VmRSS/{printf "%.2f GiB", $2/2^20}' /proc/$p/status))"
    else echo "$n: stopped"; fi
  done
  ;;
*) echo "usage: $0 start [CHAT_MODEL_FILE] | stop | status" >&2; exit 1 ;;
esac
