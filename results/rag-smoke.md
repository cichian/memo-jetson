# RAG pipeline: first end-to-end smoke test

**Reference only, not an official measurement.** Single runs, no warm-up, no power logging. Its purpose is to check that the pipeline works and to see roughly where the time goes.

- Date: 2026-12-07, about 23:20 local time. Power mode **MAXN_SUPER**. TJ 51.4 °C at start, 54.2 °C at end.
- Document: TI LM317 datasheet (`data/docs-sample/lm317.pdf`, git-ignored). It was picked only as a smoke-test sample; the real QA documents are not chosen yet.
- Index: 56 chunks of about 250 words (50-word overlap), 1024-dim vectors. Embedding all chunks took 5.1 s (11 chunks/s).
- Models: Qwen3-Embedding-0.6B Q8_0 (retrieval) + Qwen2.5-1.5B-Instruct Q4_K_M (answering), both in llama.cpp e07f2c6 on the GPU. Top 4 chunks are put in the prompt.

| Question | Answer (first line) | Retrieved pages | Embed query | Time to first token | Prompt tokens | Gen tok/s | End to end |
|---|---|---|---|---|---|---|---|
| What is the reference voltage of the LM317? | 1.25V ✅ | p.1, p.20, p.4, p.13 | 45 ms | 1.08 s | 1709 | 27.9 | 1.30 s |
| What is the maximum input-to-output voltage differential? | 40V ✅ | p.8, p.6, p.8, p.2 | 47 ms | 1.08 s | 1651 | 35.7 | 1.49 s |
| What is the typical adjustment pin current? | 500 mA ❌ (datasheet: 50 µA typ, 100 µA max) | p.5, p.22, p.21, p.1 | 48 ms | 0.89 s | 1356 | 37.2 | 1.26 s |
| How do I calculate the output voltage from R1 and R2? | VOUT = VREF (1 + R2/R1) ✅ (omits the small IADJ × R2 term) | p.13, p.19, p.17, p.20 | 53 ms | 0.64 s | 983 | 40.7 | 2.24 s |

## What this shows

- **Retrieval is cheap; reading the retrieved text is not.** Embedding the question takes ~50 ms and the vector search under 1 ms. Most of the wait is the LLM reading ~1000–1700 prompt tokens of retrieved context (0.6–1.1 s at ~1600 tok/s) before it writes anything. This is the cost MeMo aims to avoid, since its knowledge is in the model weights rather than in the prompt.
- **The wrong answer was a reading problem, not a retrieval problem.** The right chunk (p.5) was retrieved, but PDF text extraction flattens tables, so the row reads "Adjustment pin current ... 50 100 μA" with no column labels, and the 1.5B model misread it. Chip docs are table-heavy, so table handling will matter for RAG accuracy.
- **Memory:** embedding server 1.69 GiB RSS + chat server 1.80 GiB RSS = about 3.5 GiB for RAG, against 1.79 GiB for the chat model alone (MAXN_SUPER baseline). Most of the embedding server's footprint is the CUDA runtime and buffers, not its 0.6 GiB of weights.

## How to reproduce

```bash
bash scripts/rag_servers.sh start                       # both servers, ~10 s
.venv/bin/python rag/build_index.py data/docs-sample data/index-sample
.venv/bin/python rag/ask.py data/index-sample "What is the reference voltage of the LM317?"
bash scripts/rag_servers.sh stop
```
