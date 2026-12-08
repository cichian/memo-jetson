#!/usr/bin/env python3
"""Pick the long-context benchmark subset from LongBench (v1).

Usage: python3 lc/prepare.py   (reads data/longbench/{narrativeqa,musique}.jsonl, writes lc/subset.jsonl
                                and data/longbench/docs/<doc_id>.txt)

Subset (fixed, deterministic):
  - NarrativeQA: the first 5 questions of each of the 20 books/scripts -> 100 questions.
    20 documents, ~600k tokens in total, ~30k tokens each (11 of 20 are longer than 30k).
  - MuSiQue: the first 50 questions (each has its own ~16k-token set of passages) -> 50 documents.
Questions and answers are committed (lc/subset.jsonl). Document text is not (data/ is git-ignored);
it is re-created from LongBench's data.zip by this script.
LongBench: https://huggingface.co/datasets/zai-org/LongBench (revision 5e628be4), MIT license.
"""
import hashlib
import json
import os

ROOT = os.path.expanduser("~/memo")
SRC = f"{ROOT}/data/longbench"
PER_BOOK = 5
MUSIQUE_N = 50


def main():
    os.makedirs(f"{SRC}/docs", exist_ok=True)
    out = []
    for task in ("narrativeqa", "musique"):
        rows = [json.loads(l) for l in open(f"{SRC}/{task}.jsonl") if l.strip()]
        seen = {}
        for i, r in enumerate(rows):
            doc = f"{task[:3]}-{hashlib.md5(r['context'].encode()).hexdigest()[:10]}"
            seen[doc] = seen.get(doc, 0) + 1
            if task == "narrativeqa" and seen[doc] > PER_BOOK:
                continue
            if task == "musique" and i >= MUSIQUE_N:
                break
            path = f"{SRC}/docs/{doc}.txt"
            if not os.path.exists(path):
                open(path, "w").write(r["context"])
            out.append({"id": f"{task}-{i:03d}", "task": task, "doc": doc, "question": r["input"],
                        "answers": r["answers"], "longbench_id": r["_id"]})
    with open(f"{ROOT}/lc/subset.jsonl", "w") as fh:
        for q in out:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    docs = {q["doc"] for q in out}
    print(f"{len(out)} questions over {len(docs)} documents -> lc/subset.jsonl")


if __name__ == "__main__":
    main()
