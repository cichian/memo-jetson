# Long-context benchmark (LongBench NarrativeQA + MuSiQue)

**Why:** MeMo should matter most when the knowledge is too long to read at question time. On the Jetson, the 1.5B model can read at most 32k tokens, and a 30k-token prompt takes about 30 s (see `results/long-context.md`). These two datasets, which the MeMo paper also uses, have documents of about 30k tokens (NarrativeQA) and 16k tokens (MuSiQue). That allows a three-way comparison on the same questions:

| Arm | What the model sees at question time | Status |
|---|---|---|
| **full** | the whole document in the prompt (middle cut out if it is longer than 32k tokens) | `lc/run.py full` |
| **rag** | the top-4 chunks of 250 words from that document | `lc/run.py rag` |
| **memo** | nothing from the document; it queries a memory model trained on the documents (cloud) | planned |

**Subset** (`lc/subset.jsonl`, made by `lc/prepare.py`): NarrativeQA, the first 5 questions for each of its 20 books/scripts (100 questions, ~600k tokens of text), plus the first 50 MuSiQue questions (50 passage sets, ~16k tokens each). In total, the MeMo training corpus is about 1.4M tokens.

**Score:** LongBench's token-level F1 (0–100). It is the overlap between the predicted and reference answer words, after lower-casing and removing punctuation and articles. It is harsh on long or paraphrased answers, so compare arms with each other, not with absolute expectations.

**Reproduce:**
```bash
# data: LongBench data.zip (revision 5e628be4) unpacked to data/longbench/{narrativeqa,musique}.jsonl
python3 lc/prepare.py
CHAT_CTX=32768 EMBED=0 bash scripts/rag_servers.sh start
.venv/bin/python lc/run.py full results/raw/lc-full
bash scripts/rag_servers.sh stop && bash scripts/rag_servers.sh start
.venv/bin/python lc/run.py rag results/raw/lc-rag
bash scripts/rag_servers.sh stop
```
