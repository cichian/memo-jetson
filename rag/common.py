"""Shared helpers for the RAG baseline.

Two llama.cpp servers run on the Jetson (started by scripts/rag_servers.sh):
  - embedding server (Qwen3-Embedding-0.6B) on EMBED_URL: turns text into vectors
  - chat server      (Qwen2.5-1.5B-Instruct) on CHAT_URL:  writes the answer
Both use the GPU. Everything here is plain HTTP + numpy, so no PyTorch is needed.
"""
import json
import os
import time

import numpy as np
import requests

ROOT = os.path.expanduser("~/memo")
EMBED_URL = os.environ.get("EMBED_URL", "http://127.0.0.1:8081")
CHAT_URL = os.environ.get("CHAT_URL", "http://127.0.0.1:8080")

# Qwen3-Embedding is trained to see an instruction in front of *queries* (not documents).
QUERY_INSTRUCT = "Instruct: Given a question about a chip's documentation, retrieve the passages that answer it\nQuery: "


def embed(texts, batch=16):
    """Return an (n, d) float32 array of L2-normalized embeddings."""
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(f"{EMBED_URL}/v1/embeddings", json={"input": texts[i:i + batch]}, timeout=600)
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        out.extend(d["embedding"] for d in data)
    v = np.asarray(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def load_index(index_dir):
    vecs = np.load(f"{index_dir}/embeddings.npy")
    chunks = [json.loads(l) for l in open(f"{index_dir}/chunks.jsonl")]
    meta = json.load(open(f"{index_dir}/meta.json"))
    return vecs, chunks, meta


def chat_stream(messages, max_tokens=256, cache_prompt=True):
    """Stream an answer from the chat server. Returns (text, timings).

    timings: ttft_s (time to first token), total_s, n_tokens, and the server's own
    prompt/generation speeds when it reports them.
    """
    t0 = time.perf_counter()
    ttft, parts, server_timings = None, [], {}
    with requests.post(
        f"{CHAT_URL}/v1/chat/completions",
        json={"messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
              "timings_per_token": False, "cache_prompt": cache_prompt},
        stream=True, timeout=600,
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: "):
                continue
            payload = line[6:]
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            if "timings" in ev:
                server_timings = ev["timings"]
            for ch in ev.get("choices", []):
                tok = (ch.get("delta") or {}).get("content")
                if tok:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(tok)
    total = time.perf_counter() - t0
    return "".join(parts), {
        "ttft_s": ttft,
        "total_s": total,
        "prompt_tokens": server_timings.get("prompt_n"),
        "prompt_tok_s": server_timings.get("prompt_per_second"),
        "gen_tokens": server_timings.get("predicted_n"),
        "gen_tok_s": server_timings.get("predicted_per_second"),
    }
