# rag-judge-grpo

An LLM-as-judge reward scorer for a RAG (retrieval-augmented generation)
task, wired into GRPO's group-relative advantage computation -- built
from scratch and runnable offline with a deterministic mock judge.

## Why

GRPO, PPO, and DPO are all reward-agnostic optimizers: give them a
scalar reward per output and they'll optimize a policy against it. For
math or code, a verifier gives you that reward for free -- run the code,
check the answer. Most real agent tasks (RAG, summarization, customer
support, anything with free-form output) have no such verifier, so
there's nothing to optimize against by default.

The fix this project implements is **LLM-as-a-judge**: score each
candidate output with a capable model (or, for this offline demo, an
explicit rubric-based heuristic standing in for one) and feed those
scores into GRPO's group-relative advantage computation -- the same
normalization GRPO uses regardless of where the reward came from.

Concretely, this project builds:

1. A tiny **RAG pipeline** (`rag/`) that retrieves from a small in-memory
   document store and generates a *group* of candidate answers of
   deliberately different quality (grounded-and-concise,
   grounded-but-verbose, hallucinated, off-topic) -- standing in for
   several samples drawn from a real policy model.
2. A **rubric-based judge** (`judge/`) that scores each candidate on
   groundedness, relevance, and conciseness, plus a second,
   *deliberately biased* judge that rewards length instead -- making a
   documented judge failure mode (verbosity bias) something you can
   actually run and see change the rankings, not just read about.
3. **GRPO's group-relative advantage step** (`grpo/`): normalize a
   group's judge scores to zero-mean/unit-variance advantages -- no
   value network needed -- and translate each advantage into a
   reinforce/suppress/neutral training signal.

This is a from-scratch, dependency-free reimplementation built to
understand and demo that reward-signal pipeline concretely. It is not
affiliated with, and much smaller in scope than, the frameworks it takes
inspiration from:

- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) and
  [TRL](https://github.com/huggingface/trl) -- production RLHF/GRPO
  training libraries that implement the real policy-gradient update this
  project's `grpo/trainer_stub.py` only illustrates the inputs to.

## How it works

```mermaid
flowchart LR
    Q[query] --> R[rag/retriever.py<br/>TF-IDF retrieval]
    R --> P[rag/pipeline.py<br/>generate candidate group]
    P --> J[judge/scorer.py<br/>MockRubricJudge or BiasedLengthJudge]
    J --> A[grpo/advantage.py<br/>group-relative advantages]
    A --> T[grpo/trainer_stub.py<br/>reinforce / suppress / neutral]
```

## Code map

| Path | Responsibility |
|---|---|
| `rag/corpus.py` | Small in-memory document store for retrieval. |
| `rag/retriever.py` | `TfidfRetriever`: pure-Python TF-IDF + cosine similarity retrieval. |
| `rag/pipeline.py` | `generate_candidate_group()`: builds a group of 4 answer candidates of deliberately different quality for a query, standing in for several policy samples. |
| `judge/rubric.py` | `Rubric`: named, weighted scoring criteria (groundedness / relevance / conciseness). |
| `judge/scorer.py` | `MockRubricJudge` (default, offline, deterministic), `BiasedLengthJudge` (demonstrates a verbosity-bias failure mode), `OpenAIJudge` (optional real LLM judge, requires `OPENAI_API_KEY`). |
| `grpo/advantage.py` | `compute_group_relative_advantages()`: GRPO's core normalization step -- standardize a group's rewards, no value network required. |
| `grpo/trainer_stub.py` | Turns advantages into reinforce/suppress/neutral signals per candidate -- the plumbing a real policy update would consume. |
| `cli.py` | Runs the full pipeline end to end and prints a comparison table; `--show-biased-judge` re-scores the same group with `BiasedLengthJudge` to show how judge choice changes what GRPO would reinforce. |
| `tests/` | Retrieval relevance, judge score ordering (grounded > hallucinated > off-topic), the length-bias fixture, and advantage-normalization properties. |

## Run it

```bash
pip install -r requirements.txt

python cli.py
python cli.py --query "How does the mitochondria relate to photosynthesis?"
python cli.py --show-biased-judge   # see the verbosity-bias judge invert the ranking

pytest
```

Uses `MockRubricJudge` by default -- no API key or network needed. To
score with a real model instead, set `OPENAI_API_KEY` and pass
`judge.scorer.OpenAIJudge()` into `cli.run()` in place of
`MockRubricJudge()`.
