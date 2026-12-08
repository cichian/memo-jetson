# RAG on the RP2350 QA set (v0, 50 questions): first run

**Reference only, not an official measurement** (one pass, no power logging, automatic scoring only). Power mode **MAXN_SUPER** (start) / **MAXN_SUPER** (end), TJ 48.0 → 60.8 °C, 2026-12-08T00:41:31-0800 → 2026-12-08T00:42:55-0800.
Setup: `qa/rp2350_corpus.json` (157 pages of the RP2350 datasheet, 338 chunks of 250 words), Qwen3-Embedding-0.6B Q8_0, top-4 chunks, Qwen2.5-1.5B-Instruct Q4_K_M. Raw answers: `results/raw/rag-qa-v0-smoke/`.

| Metric | Value |
|---|---|
| Correct (automatic key match) | **74%** (37/50) |
| Right page among the 4 retrieved | 80% |
| Correct when the right page was retrieved | 82% |
| By type | cross-section 3/3, lookup 25/32, reasoning 1/3, table 7/11, unanswerable 1/1 |
| End-to-end latency | p50 1.67 s, p95 2.91 s |
| Time to first token (mean) | 0.90 s |
| Question embedding (mean) | 31 ms |
| Prompt size (mean) | 1579 tokens |

## Where it went wrong (13 answers)

| ID | Type | Right page retrieved? | Expected | Got (first 90 chars) |
|---|---|---|---|---|
| rp-005 | table | yes | RP2354A and RP2354B, 2 MB | The RP2350A and RP2350B members of the RP2350 family include internal flash. The RP2350A h |
| rp-008 | lookup | no | Eight 64 kB banks (16,384 x 32-bit) and two 4 kB banks (1024 x 32-bit) | The top two 4 kB regions (starting at 0x20080000 and 0x20081000) map directly to the small |
| rp-014 | lookup | yes | Switching (normal) mode, nominal 1.1 V | The core voltage regulator starts in normal mode when its input supplies are first applied |
| rp-022 | lookup | no | The ring oscillator (ROSC); the XOSC is disabled at startup | The RP2350 boot from a USB bootloader. |
| rp-024 | lookup | yes | FOUTPOSTDIV = (FREF / REFDIV) x FBDIV / (POSTDIV1 x POSTDIV2); FBDIV 16-320; POSTDIV1 and POSTDIV2 1-7 | The formula for the PLL output frequency is:  \[ FOUTPOSTDIV = \left(\frac{FREF / REFDIV}{ |
| rp-026 | reasoning | yes | 100 MHz (1200 MHz VCO divided by 12) | The PLL output frequency is 1200 MHz. |
| rp-029 | lookup | no | Output high-impedance, input buffer disabled, pulled low, isolation latches set | At first power-up, the Bank 0 GPIOs are in the reset state. |
| rp-031 | lookup | yes | UARTCLK / 16 (7.8 Mbaud at 125 MHz) | The maximum UART baud rate is 65535. |
| rp-032 | reasoning | yes | Divisor 67.817: integer part (UARTIBRD) 67, fractional part (UARTFBRD) 52 | The integer baud rate divisor (BRD_I) is 67, and the fractional baud rate divisor (BRD_F)  |
| rp-042 | table | no | 5.5 V with IOVDD = 3.3 V; 3.63 V when IOVDD = 0 V | The maximum voltage allowed on a 5 V-tolerant (FT) GPIO when IOVDD is 3.3 V is 3.63 V. Whe |
| rp-046 | table | no | 3 MHz | I don't have the exact switching frequency of the core voltage regulator from the provided |
| rp-047 | table | yes | XIP, 37.6 uA/MHz | The peripheral with the highest DVDD current per MHz in the baseline power-consumption tab |
| rp-048 | lookup | no | Increased leakage current on Bank 0 GPIOs when the pad input is enabled and the voltage is in the undefined region; the pin can be held around 2.2 V and the internal pull-down does not work | I don't know. |

## Notes

- The key match is strict string matching, so some answers marked wrong may be acceptable (for example rp-014 says "normal mode", which is the switching mode). A careful judge (human or LLM) is the next step before any official number.
- About half the errors are retrieval misses: the right page was not among the 4 chunks. The other half are reading errors, where the right page was retrieved but the 1.5B model misread a flattened table or a formula (for example rp-026 answered the 1200 MHz VCO frequency instead of the 100 MHz output).
- During the first attempt the chat server was killed by the kernel's out-of-memory killer: llama-server keeps up to 8 GiB of old prompts in RAM by default. `scripts/rag_servers.sh` now passes `--cache-ram 0`, and both servers stayed at 1.69 GiB for the whole run.
