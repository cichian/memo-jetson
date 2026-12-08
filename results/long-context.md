# Long context on the Jetson: what a ~30k-token prompt costs

**Reference only, not an official measurement** (single runs, no power logging). Date 2026-12-08, about 00:55 local time, power mode **MAXN_SUPER**, TJ 49.4 °C → 56.6 °C.
Model: Qwen2.5-1.5B-Instruct Q4_K_M, llama.cpp e07f2c6, all layers on GPU, flash attention on (`-fa 1`). Qwen2.5-1.5B's maximum context is 32,768 tokens.

| Context already in the prompt | Prompt reading speed | Time to read it | Generation speed | Process peak memory |
|---|---|---|---|---|
| ~0.5k tokens (RAG-sized) | ~1,760 tok/s | ~0.3 s | 41–45 tok/s | 1.79 GiB (official baseline) |
| 4k tokens | 1,645 tok/s | 2.5 s | 41.6 tok/s | |
| 16k tokens | 1,275 tok/s | 12.9 s | 34.7 tok/s | |
| 30k tokens | 1,005 tok/s | **30.6 s** | 30.2 tok/s | **3.91 GiB** (whole run, all depths) |

- **Putting a whole document into the prompt is possible but slow:** about 30 s before the first word at 30k tokens, versus about 0.9 s with RAG (results/rag-qa-v0.md).
- Reading speed drops by 43% and generation speed by about 30% as the context grows, because attention has to look at every earlier token.
- Memory roughly doubles (KV cache ≈ 28 KB per token for this model, so about 0.85 GiB at 30k tokens, plus larger compute buffers).
- Anything longer than 32k tokens, such as the 157-page RP2350 subset (~80k tokens), cannot be put in the prompt at all. That is the case MeMo targets.
