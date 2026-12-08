#!/usr/bin/env python3
"""Run a QA set through the RAG pipeline and score it.

Usage: .venv/bin/python rag/eval_qa.py INDEX_DIR QA.jsonl OUT_DIR [--k 4]

For every question it records the answer, the retrieved pages and the timings, then scores:
  - retrieval hit: at least one retrieved chunk comes from a gold page (QA "pages")
  - key match:     the answer contains every required key (QA "keys": a list of groups; each group
                   is a list of acceptable spellings, and one spelling per group must appear).
                   This is a rough automatic check. An LLM judge or a human check comes later.
Writes OUT_DIR/answers.jsonl and OUT_DIR/summary.json, and prints a summary.
Needs both servers from scripts/rag_servers.sh.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from ask import answer  # noqa: E402
from common import load_index  # noqa: E402


def key_match(text, keys):
    t = text.lower()
    return all(any(alt.lower() in t for alt in group) for group in keys)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return "?"


def tj():
    return sh("for z in /sys/class/thermal/thermal_zone*; do [ \"$(cat $z/type)\" = tj-thermal ] && awk '{printf \"%.1f\",$1/1000}' $z/temp; done")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("index_dir")
    ap.add_argument("qa")
    ap.add_argument("out_dir")
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()

    vecs, chunks, meta = load_index(a.index_dir)
    qa = [json.loads(l) for l in open(a.qa) if l.strip()]
    os.makedirs(a.out_dir, exist_ok=True)
    run = {"power_mode": sh("nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //'"), "tj_start_c": tj(),
           "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "index": meta, "qa_file": a.qa, "k": a.k}

    rows = []
    with open(f"{a.out_dir}/answers.jsonl", "w") as fh:
        for q in qa:
            text, hits, tm = answer(vecs, chunks, q["question"], a.k)
            pages = [h["page"] for h in hits]
            r = {"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["answer"],
                 "answer": text.strip(), "retrieved_pages": pages, "gold_pages": q["pages"],
                 "retrieval_hit": bool(set(pages) & set(q["pages"])) if q["pages"] else None,
                 "key_match": key_match(text, q["keys"]), "timings": tm}
            rows.append(r)
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{q['id']} {'OK ' if r['key_match'] else 'BAD'} hit={r['retrieval_hit']} "
                  f"{tm['end_to_end_s']:.2f}s  {r['answer'][:70]!r}", flush=True)

    run.update({"end": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tj_end_c": tj(),
                "power_mode_end": sh("nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //'")})
    answerable = [r for r in rows if r["retrieval_hit"] is not None]
    e2e = [r["timings"]["end_to_end_s"] for r in rows]
    summ = {
        "n": len(rows),
        "key_match_acc": sum(r["key_match"] for r in rows) / len(rows),
        "retrieval_hit_rate": sum(r["retrieval_hit"] for r in answerable) / len(answerable),
        "key_match_when_hit": (lambda h: sum(r["key_match"] for r in h) / len(h) if h else None)([r for r in answerable if r["retrieval_hit"]]),
        "by_type": {t: f"{sum(r['key_match'] for r in rows if r['type'] == t)}/{sum(1 for r in rows if r['type'] == t)}"
                    for t in sorted({r["type"] for r in rows})},
        "latency_s": {"p50": pct(e2e, 50), "p95": pct(e2e, 95), "mean": statistics.mean(e2e)},
        "ttft_s_mean": statistics.mean(r["timings"]["ttft_s"] for r in rows if r["timings"]["ttft_s"]),
        "embed_s_mean": statistics.mean(r["timings"]["embed_s"] for r in rows),
        "prompt_tokens_mean": statistics.mean(r["timings"]["prompt_tokens"] for r in rows if r["timings"]["prompt_tokens"]),
        "run": run,
    }
    json.dump(summ, open(f"{a.out_dir}/summary.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in summ.items() if k != "run"}, indent=2))


if __name__ == "__main__":
    main()
