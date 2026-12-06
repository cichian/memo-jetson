# Items that need sudo (for the owner)

Claude never runs sudo. These are logged here for you to decide on.

## 1. CUDA toolkit is not installed system-wide (optional, has a workaround)
- **Found:** 2026-12-06. JetPack 7.2 is only partly installed. The CUDA driver is present, but there is no `/usr/local/cuda`, no `nvcc`, and no cuBLAS.
- **Workaround in use (no sudo):** NVIDIA's official CUDA 13.2.86 redistributable tarballs (linux-sbsa: nvcc, cudart, cuBLAS 13.4, cccl, crt, nvvm, nvrtc, nvml_dev) are unpacked into `~/memo/cuda/toolkit`, which is git-ignored. The SHA-256 checksums were verified against NVIDIA's manifest. A symlink `lib64 -> lib` was added because nvcc expects `lib64/`. Programs need `LD_LIBRARY_PATH=~/memo/cuda/toolkit/lib`.
- **Proper fix, if you want it:** `sudo apt install nvidia-jetpack`, or just `sudo apt install cuda-toolkit-13-2`. Then rebuild llama.cpp against `/usr/local/cuda` and delete `~/memo/cuda`.

## 2. No swap (recommended before training or fine-tuning work)
- **Found:** 2026-12-06. Swap is 0 B and zram is not enabled. MeMo trains a small model, so later steps will need more memory headroom than the 7.2 GiB of RAM, which the CPU and GPU share.
- **Fix:**
  ```bash
  sudo fallocate -l 16G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
  ```

## 3. No pip (needed for Python tooling later)
- **Found:** 2026-12-06. `python3 -m pip` does not exist.
- **Fix:** `sudo apt install python3-pip python3-venv`. Projects should then use a venv inside `~/memo`.
- **Possible no-sudo alternative, not attempted yet:** a user-local `uv` binary or `get-pip.py --user`.
