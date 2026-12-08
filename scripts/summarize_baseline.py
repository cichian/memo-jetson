#!/usr/bin/env python3
"""Summarize one benchmark run into its own section of results/baseline.md.

Usage: summarize_baseline.py RAW_DIR MODE
  RAW_DIR  e.g. results/raw/MAXN_SUPER  (idle.meta, idle.tegrastats, <P>.meta/.json/.tegrastats)
  MODE     power-mode name, used for the section heading and markers

Only the text between <!-- BEGIN MODE --> and <!-- END MODE --> in results/baseline.md is
replaced; other sections (e.g. the 25W reference) are left untouched.
"""
import datetime, json, os, re, statistics, sys

ROOT = os.path.expanduser("~/memo")
DOC = f"{ROOT}/results/baseline.md"
ORDER = ["F16", "Q8_0", "Q4_K_M"]
RX = {
    "ram": re.compile(r"RAM (\d+)/(\d+)MB"),
    "vin": re.compile(r"VDD_IN (\d+)mW"),
    "vcg": re.compile(r"VDD_CPU_GPU_CV (\d+)mW"),
    "tj": re.compile(r"tj@([\d.]+)C"),
    "gpu": re.compile(r"GR3D_FREQ (\d+)%"),
}


def parse_tegra(path):
    s = {k: [] for k in RX}
    for line in open(path):
        for k, rx in RX.items():
            m = rx.search(line)
            if m:
                s[k].append(float(m.group(1)))
    return s


def read_meta(path):
    d = {}
    for line in open(path):
        k, _, v = line.strip().partition("=")
        if k:
            d[k] = v
    return d


def build_section(raw, mode):
    idle_meta = read_meta(f"{raw}/idle.meta")
    idle = parse_tegra(f"{raw}/idle.tegrastats")
    idle_ram = statistics.median(idle["ram"])
    idle_vin = statistics.mean(idle["vin"])

    rows, details, info = [], [], {}
    for p in ORDER:
        if not os.path.exists(f"{raw}/{p}.meta"):
            rows.append(f"| {p} | not run | | | | | | | | |")
            continue
        m = read_meta(f"{raw}/{p}.meta")
        try:
            bench = json.load(open(f"{raw}/{p}.json"))
            pp = next(b for b in bench if b["n_prompt"] > 0 and b["n_gen"] == 0)
            tg = next(b for b in bench if b["n_gen"] > 0 and b["n_prompt"] == 0)
        except Exception as e:
            rows.append(f"| {p} | FAILED: {type(e).__name__} (exit {m.get('bench_exit', '?')}) | | | | | | | | |")
            continue
        t = parse_tegra(f"{raw}/{p}.tegrastats")
        # Average power over the samples where the GPU was busy (fall back to all samples)
        act = [i for i, g in enumerate(t["gpu"]) if g > 0] or list(range(len(t["vin"])))
        vin = [t["vin"][i] for i in act]
        vcg = [t["vcg"][i] for i in act]
        peak = max(t["ram"])
        # Model memory = llama-bench's own peak RSS (see bench_baseline.sh). Older runs
        # without it fall back to system peak - idle, marked with "≈".
        rss = int(m.get("proc_peak_rss_kb", 0)) / 2**20
        model_mem = f"**{rss:.2f} GiB**" if rss else f"≈ {(peak-idle_ram)/1024:.2f} GiB"
        avail = int(m.get("mem_available_min_kb", 0)) / 2**20
        avail_cell = f"{avail:.2f} GiB" if avail else "n/a"
        mode_cell = m["power_mode"] if m["power_mode"] == m.get("power_mode_end") else f"{m['power_mode']} → {m.get('power_mode_end')} ⚠"
        rows.append(
            f"| {p} | {int(m['size_bytes'])/2**30:.2f} GiB | {pp['avg_ts']:.0f} ± {pp['stddev_ts']:.0f} | "
            f"{tg['avg_ts']:.1f} ± {tg['stddev_ts']:.1f} | {model_mem} | "
            f"{idle_ram/1024:.2f} → {peak/1024:.2f} GiB | {avail_cell} | {statistics.mean(vin)/1000:.2f} W | "
            f"{m['tj_start_c']} → {max(t['tj']):.1f} °C | {mode_cell} |"
        )
        details.append(
            f"| {p} | {statistics.mean(vcg)/1000:.2f} W | {(statistics.mean(vin)-idle_vin)/1000:.2f} W | "
            f"{max(t['vin'])/1000:.2f} W | {len(act)} | {m['tj_end_c']} °C | {m.get('bench_exit', '?')} | {m['start']} |"
        )
        info = {
            "build": f"{bench[0].get('build_commit', '?')}",
            "gpu": bench[0].get("gpu_info", "?"),
            "backend": bench[0].get("backends", "?"),
            "n_prompt": pp["n_prompt"],
            "n_gen": tg["n_gen"],
            "reps": len(pp.get("samples_ts", [])),
        }

    now = datetime.datetime.now().isoformat(timespec="seconds")
    return f"""<!-- BEGIN {mode} -->
## {mode} (official)

Generated {now} by `scripts/bench_baseline.sh`. Raw data is in `{os.path.relpath(raw, ROOT)}/`.

**Setup:** llama.cpp {info.get('build', '?')}, backend {info.get('backend', '?')} ({info.get('gpu', '?')}), all layers on GPU (`-ngl 99`).
Prompt test: {info.get('n_prompt', '?')} tokens. Generation test: {info.get('n_gen', '?')} tokens. {info.get('reps', '?')} repetitions each. tegrastats samples every 200 ms.
**Idle baseline:** {idle_meta.get('duration_s', '?')} s, median RAM {idle_ram/1024:.2f} GiB, mean VDD_IN {idle_vin/1000:.2f} W, max TJ {max(idle['tj']):.1f} °C, power mode {idle_meta.get('power_mode', '?')}, swap used {idle_meta.get('swap_used_kb', '?')} kB.

| Precision | File size | Prompt processing (tok/s) | Generation (tok/s) | Model memory (process peak RSS) | System RAM used (idle → peak) | Lowest MemAvailable | Avg power (VDD_IN) | Temperature (TJ start → max) | Power mode |
|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

| Precision | Avg VDD_CPU_GPU_CV | Avg VDD_IN above idle | Peak VDD_IN | Samples (GPU busy) | TJ at end | llama-bench exit | Start time |
|---|---|---|---|---|---|---|---|
""" + "\n".join(details) + f"""
<!-- END {mode} -->"""


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    raw, mode = os.path.abspath(sys.argv[1]), sys.argv[2]
    section = build_section(raw, mode)
    doc = open(DOC).read() if os.path.exists(DOC) else "# Baseline: Qwen2.5-1.5B-Instruct on Jetson Orin Nano Super\n"
    begin, end = f"<!-- BEGIN {mode} -->", f"<!-- END {mode} -->"
    if begin in doc and end in doc:
        doc = doc[: doc.index(begin)] + section + doc[doc.index(end) + len(end):]
    else:  # insert before the first "## " section, i.e. above the reference sections
        i = doc.find("\n## ")
        doc = (doc + "\n" + section + "\n") if i < 0 else (doc[: i + 1] + section + "\n\n" + doc[i + 1:])
    open(DOC, "w").write(doc)
    print(section)


if __name__ == "__main__":
    main()
