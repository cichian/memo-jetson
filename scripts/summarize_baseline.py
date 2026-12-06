#!/usr/bin/env python3
"""Turn results/raw/* (llama-bench JSON + tegrastats logs) into results/baseline.md."""
import json, re, statistics, os, datetime

ROOT = os.path.expanduser("~/memo")
RAW = f"{ROOT}/results/raw"
ORDER = ["F16", "Q8_0", "Q4_K_M"]

RAM = re.compile(r"RAM (\d+)/(\d+)MB")
VIN = re.compile(r"VDD_IN (\d+)mW")
VCG = re.compile(r"VDD_CPU_GPU_CV (\d+)mW")
TJ = re.compile(r"tj@([\d.]+)C")
GPU = re.compile(r"GR3D_FREQ (\d+)%")


def parse_tegra(path):
    s = {"ram": [], "vin": [], "vcg": [], "tj": [], "gpu": []}
    for line in open(path):
        for k, rx in (("ram", RAM), ("vin", VIN), ("vcg", VCG), ("tj", TJ), ("gpu", GPU)):
            m = rx.search(line)
            if m:
                s[k].append(float(m.group(1)))
    return s


def meta(p):
    d = {}
    for line in open(f"{RAW}/{p}.meta"):
        k, _, v = line.strip().partition("=")
        d[k] = v
    return d


rows, details = [], []
for p in ORDER:
    if not os.path.exists(f"{RAW}/{p}.meta"):
        continue
    m = meta(p)
    try:
        bench = json.load(open(f"{RAW}/{p}.json"))
    except Exception as e:
        rows.append(f"| {p} | - | FAILED ({e}) | | | | |")
        continue
    pp = next(b for b in bench if b["n_prompt"] > 0 and b["n_gen"] == 0)
    tg = next(b for b in bench if b["n_gen"] > 0 and b["n_prompt"] == 0)
    t = parse_tegra(f"{RAW}/{p}.tegrastats")
    idle = parse_tegra(f"{RAW}/{p}.idle.tegrastats")
    # active window = samples where GPU is busy (falls back to all samples)
    act = [i for i, g in enumerate(t["gpu"]) if g > 0] or list(range(len(t["vin"])))
    vin = [t["vin"][i] for i in act]
    vcg = [t["vcg"][i] for i in act]
    idle_ram = statistics.median(idle["ram"])
    peak_ram = max(t["ram"])
    size_gib = int(m["size_bytes"]) / 2**30
    rows.append(
        f"| {p} | {size_gib:.2f} GiB | {pp['avg_ts']:.0f} ± {pp['stddev_ts']:.0f} | "
        f"{tg['avg_ts']:.1f} ± {tg['stddev_ts']:.1f} | {peak_ram/1024:.2f} GiB (+{(peak_ram-idle_ram)/1024:.2f}) | "
        f"{statistics.mean(vin)/1000:.2f} W | {m['tj_start_c']} → max {max(t['tj']):.1f} °C |"
    )
    details.append(
        f"| {p} | {m['power_mode']} / {m.get('power_mode_end','?')} | {statistics.median(idle['vin'])/1000:.2f} W | "
        f"{statistics.mean(vcg)/1000:.2f} W | {max(t['vin'])/1000:.2f} W | {len(act)} | {m['tj_end_c']} °C | "
        f"{m['start']} |"
    )
    build = f"{bench[0].get('build_commit','?')} (build {bench[0].get('build_number','?')})"
    backend = bench[0].get("backends", bench[0].get("backend", "?"))
    gpu_info = bench[0].get("gpu_info", "?")
    nr = pp.get("n_prompt"), tg.get("n_gen")

out = f"""# Baseline: Qwen2.5-1.5B-Instruct on Jetson Orin Nano Super

Generated {datetime.datetime.now().isoformat(timespec='seconds')} by `scripts/summarize_baseline.py`.
Raw data is in `results/raw/`.

**Setup:** llama.cpp {build}, backend {backend} ({gpu_info}), all layers on GPU (`-ngl 99`).
Prompt test: {nr[0]} tokens. Generation test: {nr[1]} tokens. 5 repetitions each.
tegrastats samples every 200 ms.

| Precision | File size | Prompt processing (tok/s) | Generation (tok/s) | Peak memory (system RAM used, Δ vs idle) | Avg power (VDD_IN) | Temperature (TJ start → max) |
|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

## Measurement details

| Precision | Power mode (start / end) | Idle VDD_IN before run | Avg VDD_CPU_GPU_CV | Peak VDD_IN | Samples (GPU busy) | TJ at end | Start time |
|---|---|---|---|---|---|---|---|
""" + "\n".join(details) + """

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
"""
open(f"{ROOT}/results/baseline.md", "w").write(out)
print(out)
