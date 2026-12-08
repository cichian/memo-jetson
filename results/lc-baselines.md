# Long-context benchmark: full context vs. RAG (baselines for MeMo)

Run on 2026-12-08, 00:57–01:59 local time. Power mode **MAXN_SUPER** at the start and end of both runs. TJ max 67.4 °C (full) and 64.8 °C (RAG).
Model: Qwen2.5-1.5B-Instruct Q4_K_M, llama.cpp e07f2c6 (`llama-server`, flash attention on, prompt cache off so every question is "cold"). RAG: Qwen3-Embedding-0.6B Q8_0, 250-word chunks, top-4 chunks from the question's own document.
Questions: `lc/subset.jsonl` (100 NarrativeQA + 50 MuSiQue from LongBench). Score: LongBench token F1 (0–100). Raw data: `results/raw/lc-full/`, `results/raw/lc-rag/` (answers, per-question timings and energy, tegrastats).
*One pass per arm. This is a full measurement with power logged, but there are no repeat runs yet, so treat differences of about 1–2 F1 as noise.*

| Dataset | Arm | F1 | Latency p50 / p95 | Time to first word | Prompt size (mean) | Avg power | Energy per answer | Server memory (RSS) |
|---|---|---|---|---|---|---|---|---|
| NarrativeQA (~30k-token stories) | **full context** | **18.9** | 31.9 s / 34.4 s | 23.0 s | 23,984 tokens | 16.5 W | 393 J | 2.54 GiB |
| | **RAG** | 15.9 | **1.12 s / 1.46 s** | 0.91 s | 1,556 tokens | 15.5 W | **17.6 J** | 3.41 GiB (1.70 chat + 1.71 embedding) |
| MuSiQue (~16k-token passages, multi-hop) | **full context** | **18.2** | 13.8 s / 14.7 s | 13.0 s | 16,448 tokens | 16.1 W | 217 J | 2.54 GiB |
| | **RAG** | 11.2 | **1.07 s / 1.59 s** | 0.93 s | 1,588 tokens | 15.2 W | **17.1 J** | 3.41 GiB |

Building the RAG index (4,693 chunks from 70 documents) took 457 s once, before the questions.

## What this shows

- **The trade-off MeMo is meant to break is real on this board.** Reading the whole document gives the best accuracy, but costs 14–32 s and 200–400 J per answer. RAG is **12–28× faster and uses 13–22× less energy**, but loses 3 F1 on NarrativeQA and 7 F1 on MuSiQue. MeMo's target is full-context accuracy (or better) at RAG-like cost.
- **Multi-hop questions hurt RAG most.** MuSiQue needs facts from 2–4 passages. Top-4 chunk search often misses one hop (full context was better on 13 questions, RAG on 5).
- **The 32k limit already bites.** 40 of the 100 NarrativeQA questions had documents longer than the context, so the middle was cut out. On those, full context and RAG scored the same (23.8 vs. 23.5). On the 60 that fit, full context led clearly (15.7 vs. 10.9). Corpora longer than 32k tokens, such as our RP2350 datasheet set (~80k), are exactly where "just put it in the prompt" stops working.
- **RAG is not cheaper in memory here:** the embedding model's server (1.71 GiB) costs more than the 32k-token KV cache does (the full-context server is 2.54 GiB, compared with 1.70 GiB at 4k context). MeMo also needs a second model in memory, so memory has to be compared carefully.
- **The F1 values are low in absolute terms** for a 1.5B model, and F1 also penalises correct answers phrased differently (for example "Saltram is destitute" scores 0.20 against the reference answer). An LLM-judge score is a planned addition. Compare the arms with each other.
