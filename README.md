# Scoring RAG responses for GRPO

Score candidate answers to a retrieval-augmented generation (RAG) task and compute their group-relative advantages for GRPO. The deterministic mock judge lets you run the scoring pipeline offline.

## Why

GRPO uses scalar rewards for a group of candidate responses. A code or math
exercise may have a direct verifier. Free-form answers often need a rubric
that accounts for several aspects of quality.

This example uses a deterministic stand-in for an LLM judge. Within a group,
the implementation subtracts the mean score and divides by the population
standard deviation plus a small constant.

```math
A_i=\frac{r_i-\mu_{\mathrm{group}}}{\sigma_{\mathrm{group}}+10^{-6}}
```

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
3. **GRPO's group-relative advantage step** (`grpo/`): center and scale
   the group’s scores without a value network. Identical scores produce
   zero advantages. Translate each advantage into a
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

![Scoring RAG responses for GRPO workflow from query to grpo/trainer_stub.py](docs/architecture.svg)

## Code map

| Path | Responsibility |
|---|---|
| [`rag/corpus.py`](rag/corpus.py) | Small in-memory document store for retrieval. |
| [`rag/retriever.py`](rag/retriever.py) | `TfidfRetriever`: pure-Python TF-IDF + cosine similarity retrieval. |
| [`rag/pipeline.py`](rag/pipeline.py) | `generate_candidate_group()`: builds a group of 4 answer candidates of deliberately different quality for a query, standing in for several policy samples. |
| [`judge/rubric.py`](judge/rubric.py) | `Rubric`: named, weighted scoring criteria (groundedness / relevance / conciseness). |
| [`judge/scorer.py`](judge/scorer.py) | `MockRubricJudge` (default, offline, deterministic), `BiasedLengthJudge` (demonstrates a verbosity-bias failure mode), `OpenAIJudge` (optional real LLM judge, requires `OPENAI_API_KEY`). |
| [`grpo/advantage.py`](grpo/advantage.py) | `compute_group_relative_advantages()`: GRPO's core normalization step -- standardize a group's rewards, no value network required. |
| [`grpo/trainer_stub.py`](grpo/trainer_stub.py) | Turns advantages into reinforce/suppress/neutral signals per candidate -- the plumbing a real policy update would consume. |
| [`cli.py`](cli.py) | Runs the full pipeline end to end and prints a comparison table; `--show-biased-judge` re-scores the same group with `BiasedLengthJudge` to show how judge choice changes what GRPO would reinforce. |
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
