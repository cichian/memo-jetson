# System check

Checked 2026-12-06, no sudo used.

| Item | Value | How to check |
|---|---|---|
| Board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super | `/proc/device-tree/model` |
| OS | Ubuntu 24.04.5 LTS, kernel 6.8.12-1029-tegra (aarch64) | `uname -a`, `/etc/os-release` |
| L4T | R39.2.2 (`nvidia-l4t-core 39.2.2-20261112230500`) | `/etc/nv_tegra_release` |
| CUDA driver | 595.113, supports CUDA up to 13.2 | `nvidia-smi` |
| CUDA toolkit (nvcc, headers, cuBLAS) | Not installed at first check. **Installed 2026-12-07:** CUDA 13.2.86 in `/usr/local/cuda-13.2` | `find / -name nvcc` |
| Active libcuda | `/opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1` | symlink from `/usr/lib/aarch64-linux-gnu/libcuda.so.1` |
| Power mode | 25W (mode ID 1) at first check; **MAXN_SUPER (ID 2) since 2026-12-07**. Options: 0 = 15W, 1 = 25W, 2 = MAXN_SUPER | `nvpmodel -q` |
| CPU | 6x Cortex-A78AE, max 1728 MHz | `lscpu` |
| Memory | 7.2 GiB total (CPU and GPU share it), about 5.1 GiB available at idle, **no swap** | `free -h` |
| Disk | NVMe `/dev/nvme0n1p1`, 915 GB, 857 GB free | `df -h` |
| Idle temperature | CPU 46.6 °C, GPU 46.8 °C, TJ 47.0 °C | `/sys/class/thermal` |
| Idle power | VDD_IN about 4.5 W (whole board input) | `tegrastats` |
| Tools | cmake 3.28.3, gcc 13.3.0, Python 3.12.3 (no pip), curl, wget, tegrastats (works without sudo) | |

## What these mean

- **L4T / JetPack**: NVIDIA's Linux build for Jetson. L4T is the board support package (kernel and drivers). JetPack is L4T plus the CUDA and AI libraries.
- **CUDA driver vs. toolkit**: The driver lets the GPU *run* CUDA programs. The toolkit (`nvcc` compiler, headers, cuBLAS math library) is what you need to *build* them. This board only has the driver. Compiling llama.cpp for the GPU needs the toolkit.
- **Power mode**: Caps the board's power, which sets the clock limits. Official measurements use **MAXN_SUPER** (see `CLAUDE.md`). Only the owner changes it.
- **Unified memory**: The CPU and GPU share the same 7.2 GiB. Model weights plus the KV cache (the model's working memory) must fit in this space.
