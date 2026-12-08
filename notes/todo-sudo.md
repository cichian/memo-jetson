# Items that need sudo (for the owner)

**Status 2026-12-06:** all three steps below are done (owner ran them). Mode is MAXN_SUPER, CUDA 13.2 is in `/usr/local/cuda-13.2`, and llama.cpp is rebuilt against it (it no longer links to `~/memo/cuda`). Nothing is pending. `~/memo/cuda` and the old build were deleted on 2026-12-07 with the owner's OK.

Claude never runs sudo. Run these when you're back at the board.
Package names and sizes were checked on 2026-12-06 with `apt-cache policy` and `apt-get install --print-uris`, no root needed, against this board's configured repos (`repo.download.nvidia.com/jetson/{common,som} r39.2` plus Ubuntu noble ports). The local package lists are dated 2026-11-19, so `apt update` may change the versions and sizes slightly.

## Run these (in order)

```bash
# 0. Refresh package lists
sudo apt update

# 1. Python tooling (~10 MB download, 14 packages): needed for the RAG/MeMo scripts
sudo apt install -y python3-pip python3-venv

# 2. Full CUDA toolkit, system-wide (~3.3 GB download, 65 packages)
#    Version 13.2.2-1. Installs /usr/local/cuda-13.2 with nvcc, cudart-dev, libcublas-dev, cuda-nvml-dev, cccl, ...
sudo apt install -y cuda-toolkit-13-2

# 3. Switch to the power mode required for official measurements (may prompt for a reboot)
sudo nvpmodel -m 2      # 2 = MAXN_SUPER; check with: nvpmodel -q
```

## Which CUDA package to choose

| Package | Version | Download | What you get | Recommendation |
|---|---|---|---|---|
| `cuda-toolkit-13-2` | 13.2.2-1 | **~3.3 GB** (65 pkgs) | Compiler, headers, and math libraries (cuBLAS etc.). Everything llama.cpp needs. | **Use this** |
| `nvidia-jetpack` | 7.2.2-b56 | ~7.0 GB (139 pkgs) | The toolkit plus cuDNN, TensorRT, VPI, multimedia APIs, samples (`nvidia-jetpack-runtime` + `nvidia-jetpack-dev`) | Only if you later need TensorRT or cuDNN |

`cuda-toolkit-13`, `cuda-toolkit`, and `cuda` currently resolve to the same 13.2.2. Use the pinned `-13-2` name so a future 13.x release doesn't get pulled in by surprise. CUDA 13.2 matches the installed driver (595.113, which supports CUDA up to 13.2).

### After installing the toolkit (Claude can do this part)
- Rebuild llama.cpp against `/usr/local/cuda`:
  `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCUDAToolkit_ROOT=/usr/local/cuda`, without the rpath flags.
- Then `~/memo/cuda/` (the user-local copy, about 2.1 GB) can be deleted.

## Current workaround (in use until then)
JetPack 7.2 shipped only the CUDA *driver*, not the toolkit. NVIDIA's official CUDA 13.2.86 redistributable tarballs (linux-sbsa: nvcc, cudart, cuBLAS 13.4, cccl, crt, nvvm, nvrtc, nvml_dev) are unpacked in `~/memo/cuda/toolkit`, which is git-ignored. Their SHA-256 sums were verified. The llama.cpp binaries have an rpath to it, so no `LD_LIBRARY_PATH` is needed.

## Not to do without explicit approval
- **Swap / zram: do not create one unless the owner approves.** Swap usage would distort latency measurements. Inference only runs on the Jetson, and training happens on a cloud GPU, so the RAM-for-training reason no longer applies.
