# Baseline: Qwen2.5-1.5B-Instruct on Jetson Orin Nano Super

The official results use the **MAXN_SUPER** power mode (see `CLAUDE.md` and `notes/power-modes.md`).
To produce them, run `bash scripts/bench_baseline.sh`. The script aborts unless the mode is MAXN_SUPER, and it rewrites only the MAXN_SUPER section below.

<!-- BEGIN MAXN_SUPER -->
## MAXN_SUPER (official)

Generated 2026-12-07T23:10:43 by `scripts/bench_baseline.sh`. Raw data is in `results/raw/MAXN_SUPER/`.

**Setup:** llama.cpp e07f2c6, backend CUDA (Orin), all layers on GPU (`-ngl 99`).
Prompt test: 512 tokens. Generation test: 128 tokens. 5 repetitions each. tegrastats samples every 200 ms.
**Idle baseline:** 60 s, median RAM 3.15 GiB, mean VDD_IN 4.50 W, max TJ 48.2 °C, power mode MAXN_SUPER, swap used 0 kB.

| Precision | File size | Prompt processing (tok/s) | Generation (tok/s) | Model memory (process peak RSS) | System RAM used (idle → peak) | Lowest MemAvailable | Avg power (VDD_IN) | Temperature (TJ start → max) | Power mode |
|---|---|---|---|---|---|---|---|---|---|
| F16 | 3.32 GiB | 1949 ± 163 | 18.2 ± 0.0 | **4.14 GiB** | 3.15 → 6.28 GiB | 0.84 GiB | 17.43 W | 47.0 → 57.7 °C | MAXN_SUPER |
| Q8_0 | 1.76 GiB | 2084 ± 120 | 40.2 ± 0.1 | **2.49 GiB** | 3.15 → 4.62 GiB | 2.48 GiB | 17.72 W | 49.6 → 56.1 °C | MAXN_SUPER |
| Q4_K_M | 1.04 GiB | 1764 ± 16 | 44.8 ± 0.4 | **1.79 GiB** | 3.15 → 4.03 GiB | 3.10 GiB | 16.22 W | 49.5 → 56.1 °C | MAXN_SUPER |

| Precision | Avg VDD_CPU_GPU_CV | Avg VDD_IN above idle | Peak VDD_IN | Samples (GPU busy) | TJ at end | llama-bench exit | Start time |
|---|---|---|---|---|---|---|---|
| F16 | 6.99 W | 12.93 W | 21.34 W | 193 | 54.5 °C | 0 | 2026-12-07T23:05:26-08:00 |
| Q8_0 | 6.70 W | 13.22 W | 19.40 W | 91 | 53.2 °C | 0 | 2026-12-07T23:08:34-08:00 |
| Q4_K_M | 6.90 W | 11.71 W | 17.70 W | 84 | 52.7 °C | 0 | 2026-12-07T23:10:23-08:00 |
<!-- END MAXN_SUPER -->

### Observations (MAXN_SUPER vs. 25W reference)

Run 2 (the table above), 2026-12-07 23:04–23:11 local time, with per-process memory measurement. llama.cpp e07f2c6 built against the system CUDA 13.2 toolkit (`/usr/local/cuda`); the 25W run used the user-local copy of the same CUDA version.
Run 1 (2026-12-06, commit `7376940`) gave the same speeds and power within 1%, so the numbers are reproducible.

| Precision | Prompt processing | Generation | Avg power (VDD_IN) | Generation tok/s per W |
|---|---|---|---|---|
| F16 | 1872 → 1949 tok/s (+4%) | 16.9 → 18.2 tok/s (+8%) | 15.80 → 17.43 W (+10%) | 1.07 → 1.04 |
| Q8_0 | 1938 → 2084 tok/s (+8%) | 37.3 → 40.2 tok/s (+8%) | 16.17 → 17.72 W (+10%) | 2.31 → 2.27 |
| Q4_K_M | 1620 → 1764 tok/s (+9%) | 41.3 → 44.8 tok/s (+8%) | 14.73 → 16.22 W (+10%) | 2.80 → 2.76 |

- **MAXN_SUPER is about 4–9% faster and draws about 10% more power.** Efficiency (tokens per watt) is essentially unchanged, 1–3% lower.
- **Why only ~8%:** the memory clock (EMC) is already at its 3199 MHz maximum in 25W. What MAXN_SUPER adds is a higher GPU clock (918 → 1020 MHz, +11%) and CPU clock (1344 → 1728 MHz). Generation still sped up by 8% even though memory bandwidth did not change, so at batch size 1 this small model is not purely bandwidth-bound: GPU clock and per-token overhead also matter.
- **Temperature:** TJ peaked at 57.7 °C (F16). No thermal concern.
- **Idle power is the same in both modes:** 4.50 W (MAXN_SUPER, 60 s) vs. 4.45 W (25W, 5 s).
- **Model memory is now the benchmark process's own peak RSS.** On Jetson the GPU's buffers live in the same DRAM and are counted in the process RSS, so this covers weights, KV cache, compute buffers and the CUDA runtime. It is about 0.7–0.8 GiB more than the file size for every precision (F16 4.14 vs. 3.32 GiB; Q4_K_M 1.79 vs. 1.04 GiB); that fixed overhead is mostly the CUDA context and compute buffers.
- **Run 1's "peak − idle" was unreliable** (F16 came out at 3.09 GiB, less than its weights) because the system-wide "used RAM" from tegrastats moves when other processes run and when the kernel reclaims memory. The system RAM column is kept for context only.
- **F16 leaves little room:** while F16 ran, free memory (MemAvailable) dropped to 0.84 GiB, so an embedding model and a search index for RAG would not fit next to it without swap. Q4_K_M leaves 3.1 GiB and Q8_0 2.5 GiB.
- **Idle measurement:** one of 290 tegrastats samples showed GPU 56% (desktop activity), in both runs. Idle power and RAM were stable, so the idle numbers are usable.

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
- **Model memory (process peak RSS)**: the peak resident memory of the llama-bench process. The CPU and GPU share DRAM, so this includes the GPU buffers: weights, KV cache, compute buffers and the CUDA runtime. This is what running the model costs.
- **System RAM used (idle → peak)**: whole-board used RAM from tegrastats, median during the 60 s idle measurement, then the highest value while the model ran. It also moves with other processes, so it is context only.
- **Lowest MemAvailable**: the least memory the kernel reported as still available while the model ran, i.e. the headroom left for anything else.
- **Avg power**: The mean of VDD_IN (total board input) over the samples where the GPU was busy. It includes the board's idle draw; the second table shows the part above idle.
- **Precision**: F16 is 16 bits per weight. Q8_0 is about 8.5 bits per weight. Q4_K_M is about 4.8 bits per weight. Fewer bits mean a smaller and faster model, with some loss of accuracy. That accuracy loss is measured later in the MeMo vs. RAG work.
