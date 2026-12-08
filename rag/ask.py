#!/usr/bin/env python3
"""Answer a question with RAG and report where the time went.

Usage: .venv/bin/python rag/ask.py INDEX_DIR "question" [--k 4] [--json]

Steps:
  1. Embed the question (embedding server).
  2. Retrieve: compare it with every chunk vector (cosine similarity = dot product of
     normalized vectors) and keep the top --k chunks. At this size a plain numpy dot product
     takes well under a millisecond, so no vector database is needed.
  3. Generate: put those chunks into the prompt and let the LLM answer (chat server).
Timings: embed_s, search_s, ttft_s (time to first answer token, includes reading the prompt),
total_s. Needs both servers from scripts/rag_servers.sh.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import QUERY_INSTRUCT, chat_stream, embed, load_index  # noqa: E402

SYSTEM = ("You answer questions about chip documentation. Use only the context passages. "
          "If the answer is not in them, say you don't know. Be brief and give exact values with units.")


def retrieve(vecs, chunks, question, k):
    t0 = time.perf_counter()
    q = embed([QUERY_INSTRUCT + question])[0]
    t1 = time.perf_counter()
    scores = vecs @ q
    top = np.argsort(-scores)[:k]
    t2 = time.perf_counter()
    hits = [dict(chunks[i], score=float(scores[i])) for i in top]
    return hits, {"embed_s": t1 - t0, "search_s": t2 - t1}


def answer(vecs, chunks, question, k=4, max_tokens=256):
    t0 = time.perf_counter()
    hits, tm = retrieve(vecs, chunks, question, k)
    ctx = "\n\n".join(f"[{n}] ({h['file']}, p.{h['page']})\n{h['text']}" for n, h in enumerate(hits, 1))
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
    text, gen = chat_stream(msgs, max_tokens=max_tokens)
    tm.update(gen)
    tm["end_to_end_s"] = time.perf_counter() - t0
    return text, hits, tm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_dir")
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    vecs, chunks, _ = load_index(a.index_dir)
    text, hits, tm = answer(vecs, chunks, a.question, a.k)
    if a.json:
        print(json.dumps({"question": a.question, "answer": text,
                          "sources": [{k: h[k] for k in ("file", "page", "score")} for h in hits], "timings": tm}, indent=2))
        return
    print(text.strip(), "\n\nSources:")
    for h in hits:
        print(f"  {h['score']:.3f}  {h['file']} p.{h['page']}")
    print("\nTimings: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in tm.items()))


if __name__ == "__main__":
    main()
