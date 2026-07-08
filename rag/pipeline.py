"""Generates a *group* of candidate answers for a query.

GRPO (Group Relative Policy Optimization) needs several candidate
outputs for the same prompt to score against each other -- in a real
system these come from sampling the policy model several times (e.g. at
non-zero temperature). This module simulates that group with four fixed
answer-construction strategies of deliberately different quality, so the
downstream judge has something meaningful to discriminate between:

- ``grounded_concise``  -- a short answer built only from the single most
  relevant retrieved sentence. What you'd want a well-trained policy to
  converge towards.
- ``grounded_verbose``  -- correct, but dumps every retrieved document
  verbatim instead of synthesizing a focused answer.
- ``hallucinated``      -- ignores the retrieved documents and states a
  plausible-sounding but fabricated answer, the way an ungrounded model
  can when it pattern-matches the question instead of reading the
  context.
- ``off_topic``         -- answers a different question entirely, the
  worst case a judge needs to catch.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Tuple

from .retriever import TfidfRetriever


@dataclass
class Candidate:
    strategy: str
    text: str


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _grounded_concise(query: str, retrieved: List[Tuple[str, str, float]]) -> str:
    if not retrieved:
        return "I could not find relevant information to answer that."
    top_doc_text = retrieved[0][1]
    sentences = _split_sentences(top_doc_text)
    return sentences[0] if sentences else top_doc_text


def _grounded_verbose(query: str, retrieved: List[Tuple[str, str, float]]) -> str:
    return " ".join(text for _, text, _ in retrieved)


def _hallucinated(query: str) -> str:
    # A fixed, confident-sounding but fabricated answer that does not
    # draw on the retrieved documents at all -- standing in for a model
    # that answers from parametric memory instead of the provided
    # context, and gets it wrong.
    return ("The mitochondria was first synthesized in a laboratory in 1952 "
            "and does not occur naturally in plant or animal cells.")


def _off_topic(query: str) -> str:
    return "The stock market closed higher today amid strong earnings reports."


def generate_candidate_group(query: str, retriever: TfidfRetriever, top_k: int = 2) -> List[Candidate]:
    retrieved = retriever.retrieve(query, top_k=top_k)
    return [
        Candidate("grounded_concise", _grounded_concise(query, retrieved)),
        Candidate("grounded_verbose", _grounded_verbose(query, retrieved)),
        Candidate("hallucinated", _hallucinated(query)),
        Candidate("off_topic", _off_topic(query)),
    ]
