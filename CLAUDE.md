# MeMo on Jetson — project instructions

## Project context
Side project: reproduce and measure the method from the MeMo paper
(Memory as a Model, arXiv 2605.15156) on a Jetson Orin Nano Super
(8 GB unified CPU/GPU memory, JetPack 7.2 / L4T R39.2, root filesystem on NVMe SSD).

End goal: compare MeMo vs. RAG on chip-documentation QA in terms of
accuracy, latency, memory, and power.

The owner is a hardware engineer with zero AI background: briefly explain
what each step does and why.

## Project facts
- **Training happens in the cloud.** Training the memory model (LoRA fine-tuning) runs on a rented cloud GPU, not on the Jetson. The Jetson is used only for **inference and measurement**. Do not plan or run training on the Jetson.
- **Official measurements must use MAXN_SUPER** (nvpmodel ID 2). Record the power mode with every result. Anything measured in another mode is reference only and must be labelled that way. `scripts/bench_baseline.sh` aborts if the mode is not MAXN_SUPER.
- **Do not create swap or zram unless the owner explicitly approves.** Swap usage would distort latency measurements.
- The CUDA toolkit is the system install (CUDA 13.2 in `/usr/local/cuda`). llama.cpp in `llama.cpp/build` is built against it. The old user-local copy (`~/memo/cuda`) was deleted on 2026-12-07.

## Rules
- Never use sudo. If something requires sudo, log it in `notes/todo-sudo.md` and move on.
- Do not change the power mode (nvpmodel / jetson_clocks) or fan settings.
- Only create or modify files inside `~/memo`.
- Never commit `models/`, `llama.cpp/`, or any `.gguf` files. They are in `.gitignore`; keep it that way.
- Git: only push to `origin`. Never force push. Never delete branches.
- On errors, try reasonable fixes. Retry the same problem at most 3 times, then log it, skip it, and continue.
- Record the power mode and temperature with every measurement.

## Layout
- `notes/` — system info, summaries, todo-sudo list
- `results/` — benchmark results (markdown tables, raw logs)
- `scripts/` — measurement scripts
- `models/` — GGUF model files (git-ignored)
- `llama.cpp/` — inference engine source/build (git-ignored)
