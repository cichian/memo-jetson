#!/usr/bin/env python3
"""Long-context benchmark runner: whole document in the prompt ("full") or RAG ("rag").

Usage:
  .venv/bin/python lc/run.py full OUT_DIR [--limit N]
  .venv/bin/python lc/run.py rag  OUT_DIR [--k 4] [--limit N]
Servers: full needs the chat server with a 32k context (CHAT_CTX=32768 EMBED=0 scripts/rag_servers.sh start);
         rag needs both servers (scripts/rag_servers.sh start).

For each question in lc/subset.jsonl it records the answer, timings and the LongBench F1 score.
  - full: the document is put into the prompt (prompt templates adapted from LongBench). If it is longer
    than the context allows, the middle is cut out, as LongBench does, keeping the first and last halves.
    Prompt caching is off, so every question pays the full cost of reading the document ("cold").
  - rag:  the document is split into 250-word chunks (index built once into data/index-lc/); only that
    question's own document is searched, and the top-k chunks replace the document in the same template.
tegrastats runs during the whole run (200 ms), so each question gets its own average power and energy.
Writes OUT_DIR/answers.jsonl, OUT_DIR/tegrastats.log and OUT_DIR/summary.json.
"""
import argparse
import datetime
import json
import os
import re
import statistics
import string
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import requests

ROOT = os.path.expanduser("~/memo")
sys.path.insert(0, f"{ROOT}/rag")
from common import CHAT_URL, QUERY_INSTRUCT, chat_stream, embed  # noqa: E402

DOCS = f"{ROOT}/data/longbench/docs"
INDEX = f"{ROOT}/data/index-lc"
CTX = 32768

# Adapted from LongBench's dataset2prompt / dataset2maxlen (github.com/THUDM/LongBench, config/).
PROMPT = {
    "narrativeqa": ("You are given a story, which can be either a novel or a movie script, and a question. Answer the question "
                    "as concisely as you can, using a single phrase if possible. Do not provide any explanation.\n\n"
                    "Story: {context}\n\nNow, answer the question based on the story as concisely as you can, using a single "
                    "phrase if possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:"),
    "musique": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\n"
                "The following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me "
                "the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:"),
}
MAX_NEW = {"narrativeqa": 128, "musique": 32}


# ---- LongBench scoring (qa_f1_score) --------------------------------------------------------
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def score(pred, answers):
    return max(f1(pred, a) for a in answers)


# ---- helpers --------------------------------------------------------------------------------
def tokenize(text):
    r = requests.post(f"{CHAT_URL}/tokenize", json={"content": text}, timeout=120)
    r.raise_for_status()
    return r.json()["tokens"]


def detokenize(tokens):
    r = requests.post(f"{CHAT_URL}/detokenize", json={"tokens": tokens}, timeout=120)
    r.raise_for_status()
    return r.json()["content"]


def fit_document(task, question, doc):
    """Cut the middle of doc so that template + doc + answer fit in CTX tokens. Returns (text, n_doc_tokens, truncated)."""
    overhead = len(tokenize(PROMPT[task].format(context="", input=question))) + 64 + MAX_NEW[task]  # 64: chat template
    budget = CTX - overhead
    toks = tokenize(doc)
    if len(toks) <= budget:
        return doc, len(toks), False
    half = budget // 2
    return detokenize(toks[:half]) + detokenize(toks[-half:]), budget, True


def build_rag_index(docs):
    """Chunk every document (250 words, 50 overlap) and embed the chunks once."""
    if os.path.exists(f"{INDEX}/embeddings.npy"):
        chunks = [json.loads(l) for l in open(f"{INDEX}/chunks.jsonl")]
        if {c["doc"] for c in chunks} >= set(docs):
            return np.load(f"{INDEX}/embeddings.npy"), chunks
    chunks = []
    for d in sorted(docs):
        w = open(f"{DOCS}/{d}.txt").read().split()
        for i in range(0, max(1, len(w) - 50), 200):
            chunks.append({"doc": d, "i": len(chunks), "text": " ".join(w[i:i + 250])})
    t0 = time.perf_counter()
    vecs = embed([c["text"] for c in chunks])
    print(f"indexed {len(chunks)} chunks from {len(docs)} docs in {time.perf_counter() - t0:.0f} s", flush=True)
    os.makedirs(INDEX, exist_ok=True)
    np.save(f"{INDEX}/embeddings.npy", vecs)
    with open(f"{INDEX}/chunks.jsonl", "w") as fh:
        for c in chunks:
            fh.write(json.dumps(c) + "\n")
    return vecs, chunks


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def tj():
    return sh("for z in /sys/class/thermal/thermal_zone*; do [ \"$(cat $z/type)\" = tj-thermal ] && awk '{printf \"%.1f\",$1/1000}' $z/temp; done")


def mode():
    return sh("nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //'")


def tegra_samples(path):
    """[(epoch_seconds, vdd_in_mW, ram_MB)] from a tegrastats log (timestamps have 1 s resolution)."""
    out = []
    for line in open(path):
        m = re.match(r"(\d\d-\d\d-\d{4} \d\d:\d\d:\d\d)", line)
        v, ram = re.search(r"VDD_IN (\d+)mW", line), re.search(r"RAM (\d+)/", line)
        if m and v and ram:
            t = datetime.datetime.strptime(m.group(1), "%m-%d-%Y %H:%M:%S").timestamp()
            out.append((t, int(v.group(1)), int(ram.group(1))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["full", "rag"])
    ap.add_argument("out_dir")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(f"{ROOT}/lc/subset.jsonl")]
    if a.limit:
        qs = qs[:a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    run = {"mode": a.mode, "k": a.k if a.mode == "rag" else None, "power_mode": mode(), "tj_start_c": tj(),
           "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n": len(qs)}
    if a.mode == "rag":
        vecs, chunks = build_rag_index({q["doc"] for q in qs})
        doc_of = np.array([c["doc"] for c in chunks])

    tegra = subprocess.Popen(["tegrastats", "--interval", "200"], stdout=open(f"{a.out_dir}/tegrastats.log", "w"),
                             stderr=subprocess.STDOUT)
    time.sleep(2)
    rows = []
    try:
        with open(f"{a.out_dir}/answers.jsonl", "w") as fh:
            for n, q in enumerate(qs, 1):
                doc = open(f"{DOCS}/{q['doc']}.txt").read()
                t_start = time.time()
                t0 = time.perf_counter()
                extra = {}
                if a.mode == "full":
                    context, n_doc, trunc = fit_document(q["task"], q["question"], doc)
                    extra = {"doc_tokens_used": n_doc, "truncated": trunc}
                else:
                    qv = embed([QUERY_INSTRUCT + q["question"]])[0]
                    t1 = time.perf_counter()
                    idx = np.where(doc_of == q["doc"])[0]
                    top = idx[np.argsort(-(vecs[idx] @ qv))[:a.k]]
                    context = "\n\n".join(chunks[i]["text"] for i in sorted(top))  # keep document order
                    extra = {"retrieve_s": t1 - t0, "chunks": [int(i) for i in sorted(top)]}
                prep_s = time.perf_counter() - t0
                text, tm = chat_stream([{"role": "user", "content": PROMPT[q["task"]].format(context=context, input=q["question"])}],
                                       max_tokens=MAX_NEW[q["task"]], cache_prompt=False)
                tm["prep_s"] = prep_s
                tm["end_to_end_s"] = time.perf_counter() - t0
                r = {**q, "pred": text.strip(), "f1": score(text.strip(), q["answers"]), "timings": tm,
                     "t_start": t_start, "t_end": time.time(), **extra}
                rows.append(r)
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
                print(f"[{n}/{len(qs)}] {q['id']} f1={r['f1']:.2f} {tm['end_to_end_s']:.1f}s "
                      f"prompt={tm['prompt_tokens']} {r['pred'][:60]!r}", flush=True)
    finally:
        time.sleep(1)
        tegra.terminate()
        tegra.wait()

    # per-question power and energy from tegrastats (samples whose second falls inside the question)
    samples = tegra_samples(f"{a.out_dir}/tegrastats.log")
    for r in rows:
        s = [v for t, v, _ in samples if int(r["t_start"]) <= t <= int(r["t_end"])]
        r["avg_power_w"] = statistics.mean(s) / 1000 if s else None
        r["energy_j"] = r["avg_power_w"] * r["timings"]["end_to_end_s"] if s else None
    with open(f"{a.out_dir}/answers.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    run.update({"end": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tj_end_c": tj(), "power_mode_end": mode(),
                "tj_max_c": max((float(m) for m in re.findall(r"tj@([\d.]+)C", open(f"{a.out_dir}/tegrastats.log").read())), default=None),
                "ram_max_mb": max((x for _, _, x in samples), default=None)})
    summ = {"run": run}
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        e2e = sorted(r["timings"]["end_to_end_s"] for r in rs)
        summ[task] = {
            "n": len(rs),
            "f1": 100 * statistics.mean(r["f1"] for r in rs),
            "latency_p50_s": e2e[len(e2e) // 2],
            "latency_p95_s": e2e[min(len(e2e) - 1, int(0.95 * (len(e2e) - 1) + 0.5))],
            "ttft_mean_s": statistics.mean(r["timings"]["ttft_s"] or 0 for r in rs),
            "prompt_tokens_mean": statistics.mean(r["timings"]["prompt_tokens"] or 0 for r in rs),
            "avg_power_w": statistics.mean(r["avg_power_w"] for r in rs if r["avg_power_w"]),
            "energy_j_mean": statistics.mean(r["energy_j"] for r in rs if r["energy_j"]),
            "truncated": sum(1 for r in rs if r.get("truncated")),
        }
    json.dump(summ, open(f"{a.out_dir}/summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
