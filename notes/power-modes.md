# Power modes (nvpmodel)

Source: `/etc/nvpmodel.conf` → `/etc/nvpmodel/nvpmodel_p3767_0003_super.conf`, read 2026-12-06 without sudo.
Current mode at the time of reading: **25W (ID 1)**. This is also the default (`PM_CONFIG DEFAULT=1`).

| ID | Name | CPU cores | CPU max freq | GPU max freq | Memory (EMC) max freq | Notes |
|---|---|---|---|---|---|---|
| 0 | 15W | 6 | 1497.6 MHz | 612 MHz | 2133 MHz | |
| 1 | 25W | 6 | 1344.0 MHz | 918 MHz | 3199 MHz | **Default.** Used for the reference baseline. |
| 2 | **MAXN_SUPER** | 6 | no cap (hardware max is 1728 MHz) | no cap (hardware max) | no cap (hardware max) | **Required for all official measurements** |

In every mode, all CPUs have a minimum frequency of 729.6 MHz and the GPU minimum is 0. The GPU/framebuffer power-gating masks are the same in all three modes.
In the config, `-1` means "no cap": the clock can go up to the chip's hardware maximum.

## Why this matters for the project
- **Generation speed is limited by memory bandwidth**, so the memory clock (EMC) matters most for tokens/s. 25W already allows 3199 MHz. MAXN_SUPER removes the remaining caps on memory, GPU, and CPU, so expect it to be faster in both prompt processing and generation, at higher power.
- Interestingly, 15W allows a *higher* CPU clock than 25W (1497.6 vs. 1344 MHz) but has much lower GPU and memory clocks. CPU-bound work and GPU-bound work therefore behave differently between modes.

## Commands (for the owner; changing the mode needs sudo)
```bash
nvpmodel -q              # show the current mode (no sudo needed)
sudo nvpmodel -m 2       # switch to MAXN_SUPER (may ask to reboot)
```
Per the project rules, Claude never changes the power mode.
