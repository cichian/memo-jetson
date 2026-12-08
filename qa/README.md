# QA sets

- `rp2350_corpus.json`: which pages of the RP2350 datasheet form the corpus (157 pages), with the PDF's URL and SHA-256. The PDF is CC BY-ND 4.0, so it is not stored in this repo; download it to `data/docs-rp2350/`.
- `rp2350_qa_v0.jsonl`: 50 questions written from those pages and checked against the extracted PDF text. Fields:
  - `pages`: 1-based PDF page indices, as a PDF viewer shows them. The datasheet's printed page numbers are one lower.
  - `answer`: the reference answer.
  - `keys`: for automatic scoring, a list of groups. One spelling from each group must appear in the answer.
  - `type`: lookup, table, reasoning, cross-section, or unanswerable.
