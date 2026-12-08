#!/usr/bin/env python3
"""Build a RAG index from chip documentation.

Usage: .venv/bin/python rag/build_index.py DOCS_DIR INDEX_DIR [--words 250] [--overlap 50]

Steps (what "indexing" means):
  1. Extract text page by page from every .pdf / .txt / .md file in DOCS_DIR.
  2. Cut it into overlapping chunks of about --words words. Each chunk remembers its file and page,
     so answers can cite their source and the QA set can check that the right page was retrieved.
  3. Send each chunk to the embedding server, which returns a vector (a list of numbers that
     captures its meaning). Similar text gives similar vectors.
  4. Save the vectors (embeddings.npy), the chunk text (chunks.jsonl) and settings (meta.json).
Needs the embedding server from scripts/rag_servers.sh.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import EMBED_URL, embed  # noqa: E402


def pages(path):
    """Yield (page_number, text). Text files count as a single page 1."""
    if path.lower().endswith(".pdf"):
        from pypdf import PdfReader
        for i, p in enumerate(PdfReader(path).pages, 1):
            yield i, p.extract_text() or ""
    else:
        yield 1, open(path, encoding="utf-8", errors="replace").read()


def chunk(words, size, overlap):
    step = max(1, size - overlap)
    for i in range(0, max(1, len(words) - overlap), step):
        yield " ".join(words[i:i + size])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs_dir")
    ap.add_argument("index_dir")
    ap.add_argument("--words", type=int, default=250)
    ap.add_argument("--overlap", type=int, default=50)
    a = ap.parse_args()

    files = sorted(f for ext in ("pdf", "txt", "md") for f in glob.glob(f"{a.docs_dir}/**/*.{ext}", recursive=True))
    if not files:
        sys.exit(f"no .pdf/.txt/.md files in {a.docs_dir}")
    chunks = []
    for f in files:
        for page, text in pages(f):
            words = re.sub(r"\s+", " ", text).split()
            for c in chunk(words, a.words, a.overlap):
                if c:
                    chunks.append({"id": len(chunks), "file": os.path.relpath(f, a.docs_dir), "page": page, "text": c})
    print(f"{len(files)} files -> {len(chunks)} chunks; embedding via {EMBED_URL} ...")

    t0 = time.perf_counter()
    vecs = embed([c["text"] for c in chunks])
    dt = time.perf_counter() - t0
    os.makedirs(a.index_dir, exist_ok=True)
    np.save(f"{a.index_dir}/embeddings.npy", vecs)
    with open(f"{a.index_dir}/chunks.jsonl", "w") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta = {"files": [os.path.relpath(f, a.docs_dir) for f in files], "n_chunks": len(chunks), "dim": int(vecs.shape[1]),
            "words": a.words, "overlap": a.overlap, "embed_seconds": round(dt, 2),
            "built": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    json.dump(meta, open(f"{a.index_dir}/meta.json", "w"), indent=2)
    print(f"done: {len(chunks)} x {vecs.shape[1]} vectors in {dt:.1f} s ({len(chunks)/dt:.1f} chunks/s) -> {a.index_dir}")


if __name__ == "__main__":
    main()
