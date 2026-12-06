# Baseline: Qwen2.5-1.5B-Instruct on Jetson Orin Nano Super

The official results use the **MAXN_SUPER** power mode (see `CLAUDE.md` and `notes/power-modes.md`).
To produce them, run `bash scripts/bench_baseline.sh`. The script aborts unless the mode is MAXN_SUPER, and it rewrites only the MAXN_SUPER section below.

<!-- BEGIN MAXN_SUPER -->
## MAXN_SUPER (official)

*Pending. Not measured yet. The board is still in 25W mode; switching needs `sudo nvpmodel -m 2`.*
<!-- END MAXN_SUPER -->

## 25W (reference, not official)

Measured 2026-12-06 in **25W** mode (nvpmodel ID 1) with the earlier version of the script (commit `cb64f78`).
Raw data is in `results/raw/25W/`. Kept for comparison only.
Differences from the official method:
- The idle baseline was a 5 s sample before each model, not a 60 s idle run.
- There are no separate idle-memory or model-memory columns. The "Δ vs idle" in parentheses is the same idea.

**Setup:** llama.cpp e07f2c6, backend CUDA (Orin), all layers on GPU (`-ngl 99`).
Prompt test: 512 tokens. Generation test: 128 tokens. 5 repetitions each.
tegrastats samples every 200 ms.

| Precision | File size | Prompt processing (tok/s) | Generation (tok/s) | Peak memory (system RAM used, Δ vs idle) | Avg power (VDD_IN) | Temperature (TJ start → max) |
|---|---|---|---|---|---|---|
| F16 | 3.32 GiB | 1872 ± 150 | 16.9 ± 0.0 | 6.05 GiB (+3.88) | 15.80 W | 48.5 → max 57.5 °C |
| Q8_0 | 1.76 GiB | 1938 ± 52 | 37.3 ± 0.0 | 4.43 GiB (+1.56) | 16.17 W | 49.8 → max 55.2 °C |
| Q4_K_M | 1.04 GiB | 1620 ± 14 | 41.3 ± 0.2 | 3.88 GiB (+1.01) | 14.73 W | 49.7 → max 54.8 °C |

### Measurement details (25W)

| Precision | Power mode (start / end) | Idle VDD_IN before run | Avg VDD_CPU_GPU_CV | Peak VDD_IN | Samples (GPU busy) | TJ at end | Start time |
|---|---|---|---|---|---|---|---|
| F16 | 25W / 25W | 4.45 W | 5.72 W | 19.69 W | 211 | 54.9 °C | 2026-12-06T13:29:35-08:00 |
| Q8_0 | 25W / 25W | 4.45 W | 5.55 W | 17.74 W | 99 | 52.7 °C | 2026-12-06T13:31:42-08:00 |
| Q4_K_M | 25W / 25W | 4.45 W | 5.68 W | 16.10 W | 91 | 52.6 °C | 2026-12-06T13:33:15-08:00 |

### Observations (25W)

- **Generation speed depends on model size.** Going from F16 to Q8_0 cut the file size about in half and made generation 2.2x faster. That fits generation being memory-bandwidth-bound: effective weight traffic is about 60 GB/s for F16 and about 70 GB/s for Q8_0, close to Orin Nano Super's 102 GB/s peak.
- **Q4_K_M only gains about 10% over Q8_0 in generation, and its prompt processing is about 16% slower.** At 1 GB, the bottleneck shifts away from bandwidth toward compute and kernel overhead. The CUDA kernels also have to unpack the 4-bit "K-quant" format, which costs extra compute.
- **No thermal concerns.** TJ stayed under 58 °C in 25W mode, far from the throttle point of about 99 °C.
- **Memory:** F16 used 6.05 GiB of 7.2 GiB. With no swap, there is little headroom for anything else, such as a RAG embedding model and vector index running next to the LLM. (MeMo training runs on a cloud GPU, not here.) Q8_0 and Q4_K_M leave plenty of room.
- The first F16 prompt repetition was slower (1616 tok/s) because of GPU warm-up, which explains the large ±150.

## How to read this

- **Prompt processing (pp)**: how fast the model reads input text. This step is limited by compute, and the GPU processes many tokens in parallel.
- **Generation (tg)**: how fast it writes new tokens, one at a time. Every token has to read all the weights from DRAM, so this step is limited by **memory bandwidth**. Smaller files (lower precision) generate faster.
- **Idle memory**: The CPU and GPU share DRAM. This is the median used system RAM, from tegrastats, during the 60 s idle measurement before the benchmarks. It covers the OS, the desktop, and so on.
- **Peak memory**: the highest used system RAM while the model was running.
- **Model memory (peak − idle)**: what running the model costs, roughly: weights, KV cache, and CUDA buffers.
- **Avg power**: The mean of VDD_IN (total board input) over the samples where the GPU was busy. It includes the board's idle draw; the second table shows the part above idle.
- **Precision**: F16 is 16 bits per weight. Q8_0 is about 8.5 bits per weight. Q4_K_M is about 4.8 bits per weight. Fewer bits mean a smaller and faster model, with some loss of accuracy. That accuracy loss is measured later in the MeMo vs. RAG work.
