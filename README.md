# RAG Document Chatbot (Grounded, Extractive, No LLM Called)

A retrieval-augmented generation pipeline built from scratch:
document chunking, a TF-IDF vector store with cosine search (plus a
hashing-embedding store for comparison), and answer composition that
quotes retrieved text with chunk citations.

## Problem

Answer questions over a document collection such that every answer is
grounded in retrieved evidence and cites its source — and refuse
questions the documents don't cover.

## Approach

- **Synthetic corpus** (`src/data.py`): 12 short fictional policy
  documents (remote work, expenses, security, leave, …) and 24
  questions, each with an expected document and answer keyword so
  retrieval and answer support are measurable.
- **Chunking** (`src/rag.py`): sentence-aware windows of 2 sentences
  with 1-sentence overlap; chunk ids look like `leave#1`.
- **Vector stores**: TF-IDF with cosine similarity, and an
  alternative signed feature-hashing embedding store behind the same
  interface (lexical only; no neural embedding model is downloaded).
- **Answer composition**: the most question-relevant sentence from
  the top retrieved chunks is quoted **verbatim** with its chunk
  citation, e.g. "Full time employees receive twenty five days of
  annual leave. [leave#0]". Below a similarity threshold the bot
  refuses instead of guessing.
- **Optional LLM interface**: `OptionalLLMInterface` marks where an
  LLM generation step would plug in. It is clearly labelled and
  **never called**; no LLM is used anywhere in this project, so
  grounding can be verified mechanically (answer sentence ∈ cited
  chunk).

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                   # evaluates both stores, writes results.json
python3 -m unittest discover -s tests
```

## Actual results (from `demo.py`, 12 docs / 36 chunks / 24 questions)

| Store | Hit@1 | Hit@3 | MRR | Answer keyword support | Grounded + cited |
|---|---|---|---|---|---|
| TF-IDF | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hashing | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Perfect scores reflect a tiny, cleanly separated synthetic corpus —
both stores saturate it. The out-of-scope probe ("What is the
capital of France?") correctly returns a refusal. Example answers
with citations are in `results.json`.

## Limitations

- Tiny synthetic corpus; real collections need semantic embeddings,
  reranking, and handling of paraphrase and multi-hop questions.
- Extractive single-sentence answers cannot synthesise across
  chunks the way an LLM generator would (that step is stubbed and
  labelled unused, not faked).
- Keyword support is a weak proxy for answer correctness.
