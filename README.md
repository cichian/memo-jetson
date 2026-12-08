# Memory as a Model on the Edge: MeMo vs. RAG for Chip-Documentation QA on a Jetson Orin Nano Super

*Work in progress. Last updated 2026-12-08. Sections marked **(planned)** are not done yet.*

## Abstract

Retrieval-augmented generation (RAG) is the usual way to let a small language model answer questions about documents it was never trained on: at question time, relevant passages are searched for and pasted into the prompt. MeMo (*Memory as a Model*, Quek et al., 2026) proposes a different approach: the documents are learned in advance by a separate, small *memory model*, which the main LLM then queries in plain text. This project asks whether that trade-off pays off on an 8 GB edge device. We reproduce a scaled-down version of MeMo on an NVIDIA Jetson Orin Nano Super. We compare it with a RAG baseline on question answering over chip documentation (datasheets and reference manuals) in terms of **accuracy, latency, memory and power**. Training runs on a rented cloud GPU; the Jetson runs inference and all measurements only.

So far we have (1) characterised the inference engine on the device: Qwen2.5-1.5B-Instruct runs at 18–45 tokens/s for generation at 16–17 W, depending on precision, (2) built a measurement harness that records power mode, temperature, power and per-process memory with every result, and (3) built a working RAG pipeline. In a first smoke test, retrieval took about 50 ms per question, while about 0.6–1.1 s went to the LLM reading the retrieved passages. That reading cost is what MeMo is designed to remove.

## 1. Introduction

Engineers working with a chip constantly look things up in long PDF datasheets and reference manuals: register maps, electrical limits, timing tables. A local assistant that answers these questions on an embedded board, without sending documents to the cloud, is attractive, but the board has tight limits: 8 GB of memory shared by the CPU and GPU, and a power budget of about 25 W.

There are two ways to give a small model knowledge of such documents:

- **RAG (retrieval-augmented generation):** keep the documents as text, search them for every question, and put the best passages into the prompt. It is simple and needs no training. However, every question costs a search plus the time for the LLM to read about 1,000–2,000 extra prompt tokens, and it needs an embedding model in memory as well.
- **MeMo (memory as a model):** train a separate memory model on the documents ahead of time, so that the knowledge lives in its weights. At question time the main model asks the memory model questions in text. There is no search step and no long retrieved context, but it needs a training step and possibly several model calls per question.

**Research questions.**
1. **RQ1 (accuracy):** On chip-documentation QA, how does MeMo's answer accuracy compare with RAG's when both use models small enough for the Jetson?
2. **RQ2 (latency):** What are the end-to-end latency and its breakdown (retrieval, prompt reading, generation, number of model calls) for each approach?
3. **RQ3 (memory and power):** What is each approach's memory footprint, average power and energy per answer, and do both fit within 8 GB at the same time as the rest of the system?

## 2. Background

### 2.1 How an LLM spends its time (for hardware readers)

Answering a question has two phases:

- **Prompt processing (prefill):** the model reads all input tokens at once. This is a large matrix-matrix workload, so it is **compute-bound**, and the GPU handles many tokens in parallel (about 1,800–2,100 tokens/s here).
- **Generation (decode):** the model writes one token at a time, and each token needs all the weights read from DRAM. This is a matrix-vector workload, mostly **memory-bandwidth-bound** (about 18–45 tokens/s here, depending on the weight size).

**Quantization** stores the weights with fewer bits (F16 = 16 bits; Q8_0 ≈ 8.5 bits; Q4_K_M ≈ 4.8 bits per weight). That shrinks memory use and speeds up generation, at some cost in accuracy.

### 2.2 RAG

The documents are split into chunks of about 250 words. An *embedding model* turns each chunk into a vector, so that chunks with similar meaning get similar vectors. At question time, the question is embedded as well, the closest chunks are found by cosine similarity, and those chunks are put into the LLM prompt.

### 2.3 MeMo (Quek et al., 2026)

MeMo "encodes new knowledge into a dedicated memory model while keeping the LLM parameters unchanged" [1]. As we read the paper:

- **Training data:** a generator LLM turns the corpus into a question-answer dataset. Its pipeline covers fact extraction, consolidation, verification, entity surfacing and cross-document synthesis.
- **Memory model:** a smaller LLM fine-tuned on those QA pairs only. It never sees the raw documents.
- **Inference:** an *executive* LLM, which can be a closed API model because the interface is text only, queries the memory model over several turns. It splits the question into sub-questions, identifies the entity, then gathers facts and writes the answer.
- **Claimed advantages:** it captures relationships across documents, is robust to retrieval noise, avoids catastrophic forgetting in the main LLM, and has a retrieval cost that does not grow with corpus size.
- **Paper scale:** 14B–32B-parameter models evaluated on BrowseComp-Plus, NarrativeQA and MuSiQue, against BM25, dense RAG, graph RAG (HippoRAG2) and Cartridges.

*Some of these details (model sizes, full fine-tuning vs. LoRA, the baseline list) come from a partial read of the paper and are still to be checked against the full text.*

## 3. Experimental setup

### 3.1 Hardware and software

| Item | Value |
|---|---|
| Board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super |
| SoC | 6× Cortex-A78AE (max 1728 MHz) + Ampere GPU, 1024 CUDA cores (sm_87, max 1020 MHz) |
| Memory | 8 GB LPDDR5 shared by CPU and GPU (7.2 GiB visible), about 102 GB/s peak. **No swap** (deliberately). |
| Storage | NVMe SSD (root filesystem) |
| Software | JetPack 7.2 / L4T R39.2.2, Ubuntu 24.04, kernel 6.8.12-tegra, CUDA 13.2 (driver 595.113) |
| Inference engine | llama.cpp commit `e07f2c6`, CUDA backend, all layers on the GPU (`-ngl 99`) |
| LLM | Qwen2.5-1.5B-Instruct (official GGUF in F16, Q8_0 and Q4_K_M; SHA-256 verified) |
| Embedding model (RAG) | Qwen3-Embedding-0.6B, Q8_0 GGUF (SHA-256 verified) |

### 3.2 Measurement method

- **Power mode:** all official results use **MAXN_SUPER** (nvpmodel mode 2). The benchmark script aborts in any other mode and records the mode before and after each run. Results from other modes are labelled *reference only*.
- **Power:** `tegrastats` every 200 ms. We report VDD_IN (total board input) averaged over the samples where the GPU is busy, plus VDD_CPU_GPU_CV and the part above idle.
- **Idle baseline:** 60 s with nothing else running, after the 1-min load average drops to ≤ 1.0 and TJ ≤ 50 °C.
- **Memory:** the benchmark process's **peak RSS** (VmHWM). On Jetson, GPU buffers live in the same DRAM and are counted in RSS, so this includes weights, KV cache, compute buffers and the CUDA runtime. We also record whole-board used RAM and the lowest MemAvailable (headroom left).
- **Temperature:** junction temperature (TJ) at start, end and peak of every run. Each run starts after a cool-down to TJ ≤ 50 °C.
- **Throughput:** `llama-bench`, with a 512-token prompt and 128 generated tokens, 5 repetitions, reported as mean ± standard deviation.
- **No swap and no other workloads** during measurement. Swap would distort latency.

## 4. Results so far

### 4.1 Inference baseline (MAXN_SUPER, official)

Qwen2.5-1.5B-Instruct, run on 2026-12-07. Full tables and raw data are in [`results/baseline.md`](results/baseline.md) and [`results/raw/MAXN_SUPER/`](results/raw/MAXN_SUPER/).

| Precision | File size | Prompt (tok/s) | Generation (tok/s) | Model memory (peak RSS) | Free memory left (min) | Avg power | TJ max |
|---|---|---|---|---|---|---|---|
| F16 | 3.32 GiB | 1949 ± 163 | 18.2 ± 0.0 | 4.14 GiB | 0.84 GiB | 17.43 W | 57.7 °C |
| Q8_0 | 1.76 GiB | 2084 ± 120 | 40.2 ± 0.1 | 2.49 GiB | 2.48 GiB | 17.72 W | 56.1 °C |
| Q4_K_M | 1.04 GiB | 1764 ± 16 | 44.8 ± 0.4 | 1.79 GiB | 3.10 GiB | 16.22 W | 56.1 °C |

Idle: 4.50 W, TJ 48 °C.

**Findings.**
- Generation speed tracks weight size: going from F16 to Q8_0 halves the weights and gives 2.2× faster generation, which is consistent with a bandwidth-bound decode. Going to Q4_K_M only adds about 11%, because at around 1 GB the overhead of unpacking 4-bit weights and of launching kernels starts to dominate.
- There is a fixed overhead of about 0.7–0.8 GiB on top of the weights (CUDA context and compute buffers).
- **F16 leaves only 0.84 GiB free, so it cannot share the board with a RAG embedding model.** Q8_0 and Q4_K_M are the practical choices.
- Temperatures stay far below the throttle point (~99 °C).

### 4.2 Power-mode sensitivity (MAXN_SUPER vs. 25W)

| Precision | Generation, 25W → MAXN_SUPER | Power | tok/s per W |
|---|---|---|---|
| F16 | 16.9 → 18.2 (+8%) | 15.80 → 17.43 W (+10%) | 1.07 → 1.04 |
| Q8_0 | 37.3 → 40.2 (+8%) | 16.17 → 17.72 W (+10%) | 2.31 → 2.27 |
| Q4_K_M | 41.3 → 44.8 (+8%) | 14.73 → 16.22 W (+10%) | 2.80 → 2.76 |

MAXN_SUPER is about 8% faster at about 10% more power, so efficiency barely changes. The memory clock is already at its maximum (3199 MHz) in 25W, and MAXN_SUPER only raises the GPU clock (918 → 1020 MHz) and the CPU clock. An 8% speed-up with unchanged memory bandwidth shows that decoding a 1.5B model at batch size 1 is not *purely* bandwidth-bound.

### 4.3 RAG pipeline: first smoke test (reference only)

Pipeline: PDF → per-page text → 250-word chunks → Qwen3-Embedding-0.6B → top-4 cosine search (numpy) → Qwen2.5-1.5B Q4_K_M. Both models are served by `llama-server` on the GPU. Test document: the TI LM317 datasheet, chosen only as a sample. Details are in [`results/rag-smoke.md`](results/rag-smoke.md).

| Stage | Time per question |
|---|---|
| Embed the question | ~50 ms |
| Vector search (56 chunks) | < 1 ms |
| LLM reads the prompt (1,000–1,700 tokens) | 0.6–1.1 s |
| End to end (short answers) | 1.3–2.2 s |

- 3 of 4 answers were correct. The failure was caused by text extraction, not retrieval: the correct page was found, but the PDF table flattened to "50 100 µA" with no column labels, and the model answered "500 mA". **Tables are a known weak point of RAG on datasheets.**
- RAG needs about **3.5 GiB** (embedding server 1.69 GiB + chat server 1.80 GiB), compared with 1.8 GiB for the chat model alone.

### 4.4 RAG on the RP2350 QA set (v0, reference only)

We use the **Raspberry Pi RP2350 datasheet** as the chip document: it is public, table-heavy, and recent enough that the 1.5B model is unlikely to know its details. The corpus is 157 selected pages, about 80k tokens ([`qa/rp2350_corpus.json`](qa/rp2350_corpus.json)). That is more than the model's 32k-token context, so the whole document cannot simply be put in the prompt. The first 50 questions ([`qa/rp2350_qa_v0.jsonl`](qa/rp2350_qa_v0.jsonl)) were each checked against the PDF text.

RAG answered **74%** correctly (automatic key match), with p50 latency 1.67 s and the right page retrieved 80% of the time. About half the errors were retrieval misses, and half were the model misreading flattened tables. Details are in [`results/rag-qa-v0.md`](results/rag-qa-v0.md).

### 4.5 What long context costs on the Jetson (reference only)

| Context in prompt | Time to read it | Generation | Peak memory |
|---|---|---|---|
| ~1.6k tokens (RAG) | ~0.9 s | ~40 tok/s | 1.79 GiB |
| 16k tokens | 12.9 s | 34.7 tok/s | |
| 30k tokens | **30.6 s** | 30.2 tok/s | 3.91 GiB |

Reading a 30k-token document costs about 30 s before the first word and twice the memory. Details are in [`results/long-context.md`](results/long-context.md).

### 4.6 Long-context benchmark: full context vs. RAG (MeMo baselines)

We added 150 questions from LongBench's **NarrativeQA** (100 questions over 20 stories of about 30k tokens each) and **MuSiQue** (50 multi-hop questions, about 16k tokens of passages each). These are the datasets the MeMo paper uses, and they are sized to the model's 32k-token context. See [`lc/README.md`](lc/README.md).

| Dataset | Arm | F1 | Latency p50 | Energy / answer |
|---|---|---|---|---|
| NarrativeQA | full context | **18.9** | 31.9 s | 393 J |
| | RAG (top-4) | 15.9 | **1.1 s** | **17.6 J** |
| MuSiQue | full context | **18.2** | 13.8 s | 217 J |
| | RAG (top-4) | 11.2 | **1.1 s** | **17.1 J** |

Reading the whole document is the most accurate, but it is 12–28× slower and uses 13–22× more energy than RAG. RAG loses the most on multi-hop questions. **MeMo has to beat this trade-off:** full-context accuracy at RAG-like cost. Details are in [`results/lc-baselines.md`](results/lc-baselines.md).

## 5. Planned experiments **(planned)**

1. **QA dataset.** RP2350 datasheet chosen; 50 questions done (v0). Extend to 100–200, with more multi-hop and table questions, and keep test questions separate from MeMo's training data.
2. **Long-context baselines (done, §4.6)** for NarrativeQA and MuSiQue: full context vs. RAG. Next: repeat runs and an LLM-judge score.
3. **RAG baseline on RP2350, fully measured.** Run the QA set with the scoring and power logging used in §3.2. Then vary the chunk size, top-k and table-aware PDF extraction.
4. **MeMo, scaled to the edge.** Generate the QA training data with a large model, fine-tune a small memory model (≤ 1.5B) on a rented cloud GPU, and convert it to GGUF for llama.cpp. On the Jetson, the executive (Qwen2.5-1.5B or a slightly larger model) queries the memory model over several turns. A single-turn variant, where you just ask the memory model directly, is the simplest point of comparison.
5. **Metrics:** exact-match / LLM-judged accuracy, end-to-end latency (p50/p95) with a per-stage breakdown, number of model calls, peak memory, average power and **energy per answer** (J).

## 6. Limitations and threats to validity

- **Scale.** The paper uses 14B–32B models; we use ≤ 1.5B to fit 8 GB. Our conclusions are about MeMo *on the edge*, not a replication of the paper's numbers.
- **One board, one engine.** All numbers come from one Jetson and one llama.cpp version. Other runtimes (for example TensorRT-LLM) may shift latency and power.
- **Power measurement** uses the on-board INA sensors via tegrastats at 200 ms resolution. That suits averages over seconds, not individual token timing.
- **Background load.** The device runs a desktop session. Idle is measured each time and subtracted where relevant, and memory is measured per process to limit this effect.
- **Datasheet text extraction** (tables, figures, footnotes) affects RAG directly, and MeMo only indirectly, through its training data. We will report which extraction method is used.

## 7. Reproducing

```bash
# 0. One-time owner setup (needs sudo): see notes/todo-sudo.md
#    python3-venv, cuda-toolkit-13-2, and nvpmodel -m 2 (MAXN_SUPER)

# 1. Build llama.cpp (git-ignored) against the system CUDA toolkit
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout e07f2c6
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCUDAToolkit_ROOT=/usr/local/cuda
cmake --build build -j 4 && cd ..

# 2. Models (git-ignored) go in models/: Qwen2.5-1.5B-Instruct GGUF (fp16, q8_0, q4_k_m)
#    from Qwen/Qwen2.5-1.5B-Instruct-GGUF, and Qwen3-Embedding-0.6B-Q8_0.gguf from Qwen/Qwen3-Embedding-0.6B-GGUF

# 3. Inference baseline (~10 min; aborts unless MAXN_SUPER)
bash scripts/bench_baseline.sh

# 4. RAG
python3 -m venv .venv && .venv/bin/pip install -r rag/requirements.txt
bash scripts/rag_servers.sh start
.venv/bin/python rag/build_index.py <docs_dir> <index_dir>
.venv/bin/python rag/ask.py <index_dir> "your question"
bash scripts/rag_servers.sh stop
```

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | `bench_baseline.sh` (official benchmark), `measure_idle.sh`, `summarize_baseline.py`, `rag_servers.sh` |
| `rag/` | RAG pipeline: `build_index.py`, `ask.py`, `common.py` |
| `results/` | Result write-ups (`baseline.md`, `rag-smoke.md`) and raw logs (`raw/`: tegrastats, llama-bench JSON, metadata) |
| `notes/` | System info, power modes, session summaries, owner to-do list |
| `models/`, `llama.cpp/`, `data/` | Git-ignored: model weights, engine build, documents and indexes |

## References

1. R. W. H. Quek, S. Lee, A. W. L. Leong, A. Verma, A. Prakash, N. F. Chen, B. K. H. Low, D. Rus, A. Solar-Lezama. *MeMo: Memory as a Model.* arXiv:2605.15156, 2026. https://arxiv.org/abs/2605.15156
2. P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020. arXiv:2005.11401.
3. Qwen Team. *Qwen2.5 Technical Report.* arXiv:2412.15115, 2024.
4. Qwen Team. *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models.* arXiv:2506.05176, 2025.
5. G. Gerganov et al. *llama.cpp.* https://github.com/ggml-org/llama.cpp
6. NVIDIA. *Jetson Orin Nano Super Developer Kit.* https://developer.nvidia.com/embedded/jetson-orin-nano-developer-kit
