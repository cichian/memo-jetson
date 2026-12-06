# Baseline: Qwen2.5-1.5B-Instruct on Jetson Orin Nano Super

Generated 2026-12-06T13:34:02 by `scripts/summarize_baseline.py`.
Raw data is in `results/raw/`.

**Setup:** llama.cpp e07f2c6 (build 1), backend CUDA (Orin), all layers on GPU (`-ngl 99`).
Prompt test: 512 tokens. Generation test: 128 tokens. 5 repetitions each.
tegrastats samples every 200 ms.

| Precision | File size | Prompt processing (tok/s) | Generation (tok/s) | Peak memory (system RAM used, Δ vs idle) | Avg power (VDD_IN) | Temperature (TJ start → max) |
|---|---|---|---|---|---|---|
| F16 | 3.32 GiB | 1872 ± 150 | 16.9 ± 0.0 | 6.05 GiB (+3.88) | 15.80 W | 48.5 → max 57.5 °C |
| Q8_0 | 1.76 GiB | 1938 ± 52 | 37.3 ± 0.0 | 4.43 GiB (+1.56) | 16.17 W | 49.8 → max 55.2 °C |
| Q4_K_M | 1.04 GiB | 1620 ± 14 | 41.3 ± 0.2 | 3.88 GiB (+1.01) | 14.73 W | 49.7 → max 54.8 °C |

## Measurement details

| Precision | Power mode (start / end) | Idle VDD_IN before run | Avg VDD_CPU_GPU_CV | Peak VDD_IN | Samples (GPU busy) | TJ at end | Start time |
|---|---|---|---|---|---|---|---|
| F16 | 25W / 25W | 4.45 W | 5.72 W | 19.69 W | 211 | 54.9 °C | 2026-12-06T13:29:35-08:00 |
| Q8_0 | 25W / 25W | 4.45 W | 5.55 W | 17.74 W | 99 | 52.7 °C | 2026-12-06T13:31:42-08:00 |
| Q4_K_M | 25W / 25W | 4.45 W | 5.68 W | 16.10 W | 91 | 52.6 °C | 2026-12-06T13:33:15-08:00 |

## Observations

- **Generation speed depends on model size.** Going from F16 to Q8_0 cut the file size about in half and made generation 2.2x faster. That fits generation being memory-bandwidth-bound: effective weight traffic is about 60 GB/s for F16 and about 70 GB/s for Q8_0, close to Orin Nano Super's 102 GB/s peak.
- **Q4_K_M only gains about 10% over Q8_0 in generation, and its prompt processing is about 16% slower.** At 1 GB, the bottleneck shifts away from bandwidth toward compute and kernel overhead. The CUDA kernels also have to unpack the 4-bit "K-quant" format, which costs extra compute.
- **No thermal concerns.** TJ stayed under 58 °C in 25W mode, far from the throttle point of about 99 °C.
- **Memory:** F16 used 6.05 GiB of 7.2 GiB. With no swap, there is little headroom for anything else, such as a RAG embedding model or MeMo training. Q8_0 and Q4_K_M leave plenty of room.
- The first F16 prompt repetition was slower (1616 tok/s) because of GPU warm-up, which explains the large ±150.

## How to read this

- **Prompt processing (pp)**: how fast the model reads input text. This step is limited by compute, and the GPU processes many tokens in parallel.
- **Generation (tg)**: how fast it writes new tokens, one at a time. Every token has to read all the weights from DRAM, so this step is limited by **memory bandwidth**. Smaller files (lower precision) generate faster.
- **Peak memory**: The CPU and GPU share DRAM, so this is the total used system RAM from tegrastats. The number in parentheses is the increase over the idle reading just before the run, which is roughly the model's footprint: weights, KV cache, and CUDA buffers.
- **Avg power**: The mean of VDD_IN (total board input) over the samples where the GPU was busy. It includes the board's idle draw of about 4.5 W.
- **Precision**: F16 is 16 bits per weight. Q8_0 is about 8.5 bits per weight. Q4_K_M is about 4.8 bits per weight. Fewer bits mean a smaller and faster model, with some loss of accuracy. That accuracy loss is measured later in the MeMo vs. RAG work.
