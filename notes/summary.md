# Session summary: 2026-12-06

## Completed

| Step | Status | Output |
|---|---|---|
| 1. CLAUDE.md | Done | `CLAUDE.md` (project context and rules) |
| 2. System check | Done | `notes/system.md` |
| 3. Build llama.cpp with CUDA | Done (3rd attempt) | `~/memo/llama.cpp/build/bin/` (`llama-bench`, `llama-cli`, `llama-server`), llama.cpp commit `e07f2c6` |
| 4. Download models | Done, SHA-256 verified | `~/memo/models/`: fp16 (3.3 GiB), q8_0 (1.8 GiB), q4_k_m (1.0 GiB), from the official `Qwen/Qwen2.5-1.5B-Instruct-GGUF` repo |
| 5. Benchmark | Done | `results/baseline.md`, raw data in `results/raw/` |
| 6. Commit and push | Done | `origin/main` @ `cb64f78` |
| 7. This summary | Done | `notes/summary.md` |

### Baseline results (25W mode, all layers on GPU)

| Precision | Size | Prompt (tok/s) | Generation (tok/s) | Peak RAM | Avg power | TJ max |
|---|---|---|---|---|---|---|
| F16 | 3.32 GiB | 1872 | 16.9 | 6.05 GiB | 15.8 W | 57.5 °C |
| Q8_0 | 1.76 GiB | 1938 | 37.3 | 4.43 GiB | 16.2 W | 55.2 °C |
| Q4_K_M | 1.04 GiB | 1620 | 41.3 | 3.88 GiB | 14.7 W | 54.8 °C |

In short: generation speed is limited by memory bandwidth, so smaller files generate faster. Q8_0 is the sweet spot: 2.2x faster than F16, nearly the same as Q4_K_M, and it should lose less accuracy than Q4_K_M. F16 uses 6 of 7.2 GiB of RAM, which leaves almost nothing for RAG or MeMo alongside it.

## Problems and how they were solved

1. **The CUDA toolkit is not installed.** Only the CUDA driver is present: no `nvcc`, no headers, no cuBLAS. Installing it with apt needs sudo.
   **Fix (no sudo):** Downloaded NVIDIA's official CUDA 13.2.86 redistributable tarballs (linux-sbsa, the build that covers Jetson in CUDA 13), checked their SHA-256 sums, and unpacked them to `~/memo/cuda/toolkit`. Added `cuda/` to `.gitignore`. Added a `lib64 -> lib` symlink because nvcc looks in `lib64`. A test kernel ran correctly on the Orin GPU (sm_87).
2. **Build failure 1:** `nvml.h: No such file or directory`.
   **Fix:** Added the `cuda_nvml_dev` redist package. It also passed the checksum check.
3. **Build failure 2:** Link error, `undefined reference to cudaMalloc@libcudart.so.13`. The linker couldn't find libraries in the private toolkit folder.
   **Fix:** Reconfigured with `-Wl,-rpath,<toolkit>/lib -Wl,-rpath-link,<toolkit>/lib`. The binaries now also find the CUDA libraries at runtime without `LD_LIBRARY_PATH`.
4. **Process-handling mistakes (mine; no effect on the results):**
   - A `pkill -f` pattern matched my own shell and killed it.
   - A wait loop never ended because its `pgrep -f` matched itself.

   Both were cleaned up by stopping the processes by exact PID.
5. **Background-task notifications were wrong several times this session.** They reported "completed, exit 0" while the build was still running or had actually failed. One monitor event showed a build status line that didn't exist on disk.
   **How I handled it:** I checked every result directly: status files written by the job itself, `ps`, and the logs. Every number in `results/` comes from files on disk, not from notifications.

## Rules check
- Never used sudo. Never changed the power mode or fan; the mode was 25W at the start and end of every run.
- All changes are inside `~/memo`. No models, llama.cpp, cuda, or `.gguf` files were committed.
- Pushed only to `origin/main`. No force push, and no branches deleted.

## Needs your action
1. **Read `notes/todo-sudo.md`.** It lists:
   - (a) optional: a proper system-wide CUDA toolkit install
   - (b) **recommended before MeMo training:** a 16 GB swap file
   - (c) `python3-pip` / `python3-venv`, which the next steps need for Python tooling such as tokenizers, embedding models for RAG, and training code
2. **Decide which precision to use for the MeMo vs. RAG comparison.** I recommend **Q8_0**: it's fast, uses little memory, and should lose very little accuracy compared with Q4_K_M. Use F16 as the accuracy reference if memory allows.
3. Optional: re-run in MAXN_SUPER mode for comparison. Only you can change the power mode. Afterwards, re-run `scripts/bench_baseline.sh`; it records the mode automatically.

## How to re-run
```bash
cd ~/memo && bash scripts/bench_baseline.sh   # about 4 min; rewrites results/raw/* and results/baseline.md
```

---

## Update 2026-12-06 (later): plan changes, no measurements taken

- **Training moves to the cloud.** MeMo memory-model training (LoRA) runs on a rented cloud GPU; the Jetson does inference and measurement only.
- **Official measurements use MAXN_SUPER only.** The 25W table above is now labelled *reference, not official* in `results/baseline.md`. Its raw data moved to `results/raw/25W/`.
- **No swap without the owner's approval.** Swap would distort latency. This replaces the swap recommendation in "Needs your action" above.
- `notes/todo-sudo.md` now lists the exact commands: `python3-pip python3-venv` (~10 MB) and `cuda-toolkit-13-2` (~3.3 GB), plus `sudo nvpmodel -m 2`.
- `notes/power-modes.md` lists the three modes: 0 = 15W, 1 = 25W (default), 2 = MAXN_SUPER.
- New `scripts/measure_idle.sh` (60 s idle). `scripts/bench_baseline.sh` now checks the power mode (aborts unless MAXN_SUPER), runs the idle measurement, runs all three benchmarks, and writes the MAXN_SUPER section with idle-memory and model-memory columns. Only syntax-checked; not run yet.
