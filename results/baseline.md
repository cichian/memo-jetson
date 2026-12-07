# Baseline: Qwen2.5-1.5B-Instruct on Jetson Orin Nano Super

The official results use the **MAXN_SUPER** power mode (see `CLAUDE.md` and `notes/power-modes.md`).
To produce them, run `bash scripts/bench_baseline.sh`. The script aborts unless the mode is MAXN_SUPER, and it rewrites only the MAXN_SUPER section below.

<!-- BEGIN MAXN_SUPER -->
## MAXN_SUPER (official)

Generated 2026-12-06T22:58:08 by `scripts/bench_baseline.sh`. Raw data is in `results/raw/MAXN_SUPER/`.

**Setup:** llama.cpp e07f2c6, backend CUDA (Orin), all layers on GPU (`-ngl 99`).
Prompt test: 512 tokens. Generation test: 128 tokens. 5 repetitions each. tegrastats samples every 200 ms.
**Idle baseline:** 60 s, median RAM 3.09 GiB, mean VDD_IN 4.46 W, max TJ 49.3 °C, power mode MAXN_SUPER, swap used 0 kB.

| Precision | File size | Prompt processing (tok/s) | Generation (tok/s) | Idle memory | Peak memory | Model memory (peak − idle) | Avg power (VDD_IN) | Temperature (TJ start → max) | Power mode |
|---|---|---|---|---|---|---|---|---|---|
| F16 | 3.32 GiB | 1959 ± 183 | 18.2 ± 0.0 | 3.09 GiB | 6.18 GiB | **3.09 GiB** | 17.32 W | 48.2 → 58.4 °C | MAXN_SUPER |
| Q8_0 | 1.76 GiB | 2082 ± 110 | 40.4 ± 0.1 | 3.09 GiB | 4.50 GiB | **1.41 GiB** | 17.66 W | 49.5 → 56.2 °C | MAXN_SUPER |
| Q4_K_M | 1.04 GiB | 1761 ± 26 | 44.8 ± 0.4 | 3.09 GiB | 3.95 GiB | **0.86 GiB** | 16.37 W | 49.7 → 56.1 °C | MAXN_SUPER |

| Precision | Avg VDD_CPU_GPU_CV | Avg VDD_IN above idle | Peak VDD_IN | Samples (GPU busy) | TJ at end | llama-bench exit | Start time |
|---|---|---|---|---|---|---|---|
| F16 | 6.93 W | 12.86 W | 21.54 W | 195 | 55.3 °C | 0 | 2026-12-06T22:53:52-08:00 |
| Q8_0 | 6.68 W | 13.20 W | 19.40 W | 92 | 53.1 °C | 0 | 2026-12-06T22:56:09-08:00 |
| Q4_K_M | 6.97 W | 11.91 W | 17.66 W | 82 | 52.9 °C | 0 | 2026-12-06T22:57:44-08:00 |
<!-- END MAXN_SUPER -->

### Observations (MAXN_SUPER vs. 25W reference)

First official run, 2026-12-06 22:52–22:58 (local time). llama.cpp e07f2c6 rebuilt against the system CUDA 13.2 toolkit (`/usr/local/cuda`); the 25W run used the user-local copy of the same CUDA version.

| Precision | Prompt processing | Generation | Avg power (VDD_IN) | Generation tok/s per W |
|---|---|---|---|---|
| F16 | 1872 → 1959 tok/s (+5%) | 16.9 → 18.2 tok/s (+8%) | 15.80 → 17.32 W (+10%) | 1.07 → 1.05 |
| Q8_0 | 1938 → 2082 tok/s (+7%) | 37.3 → 40.4 tok/s (+8%) | 16.17 → 17.66 W (+9%) | 2.31 → 2.29 |
| Q4_K_M | 1620 → 1761 tok/s (+9%) | 41.3 → 44.8 tok/s (+8%) | 14.73 → 16.37 W (+11%) | 2.80 → 2.74 |

- **MAXN_SUPER is about 5–9% faster and draws about 10% more power.** Efficiency (tokens per watt) is essentially unchanged, about 2% lower.
- **Why only ~8%:** the memory clock (EMC) is already at its 3199 MHz maximum in 25W. What MAXN_SUPER adds is a higher GPU clock (918 → 1020 MHz, +11%) and CPU clock (1344 → 1728 MHz). Generation still sped up by 8% even though memory bandwidth did not change, so at batch size 1 this small model is not purely bandwidth-bound: GPU clock and per-token overhead also matter.
- **Temperature:** TJ peaked at 58.4 °C (F16), about 1 °C above 25W. No thermal concern.
- **Idle power is the same in both modes:** 4.46 W (MAXN_SUPER, 60 s) vs. 4.45 W (25W, 5 s).
- **Caveat on "model memory":** idle RAM was 3.09 GiB in this run vs. about 2.16 GiB in the 25W run, because more background processes were running (two Claude Code sessions, the GNOME desktop). Peak RAM was similar (6.18 vs. 6.05 GiB for F16), so peak − idle came out smaller: 3.09 GiB for F16, which is less than the 3.32 GiB weight file. That cannot be the model's real footprint. Most likely the kernel reclaimed some memory counted as "used" at idle once the model loaded. Treat the model-memory column as approximate; a per-process measurement (or llama.cpp's own buffer report) would be more reliable and is a possible follow-up.
- **Idle-measurement note:** the run started right after the llama.cpp build, so the 1-min load average was 1.19 at the start (warning printed); one of 290 tegrastats samples showed GPU 57% (desktop activity). Idle power and RAM were stable, so the idle numbers are usable. `bench_baseline.sh` now waits for the load average to fall to ≤ 1.0 before the idle measurement.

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
