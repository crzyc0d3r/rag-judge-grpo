"""LLM-as-judge reward scorers.

The article this project is based on argues that for open-ended tasks
(RAG, summarization, most agent work) there is no automatic verifier the
way there is for math or code, so a capable judge model scores candidate
outputs against each other instead, and those scores become the reward
signal fed into GRPO.

``MockRubricJudge`` is the default: a deterministic, dependency-free
heuristic scorer that applies ``judge.rubric.Rubric`` using simple word
overlap statistics, so the whole project runs offline with no API key.
``OpenAIJudge`` shows how a real LLM judge would be wired in instead,
using the same interface -- swapping judges never touches
``grpo/advantage.py`` or the pipeline.

``BiasedLengthJudge`` deliberately reproduces a known judge failure mode
(rewarding verbosity/confidence over correctness) called out in the
article, so its effect on the resulting GRPO advantages is directly
visible in ``cli.py``'s output instead of just described in prose.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Protocol, Tuple

from .rubric import DEFAULT_RUBRIC, Rubric


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


@dataclass
class JudgeResult:
    score: float          # in [0, 1]
    rationale: str


class Judge(Protocol):
    def score(self, query: str, candidate_text: str, retrieved_docs: List[Tuple[str, str, float]]) -> JudgeResult:
        ...


@dataclass
class MockRubricJudge:
    """Deterministic rubric-based judge. No API key or network needed."""

    rubric: Rubric = DEFAULT_RUBRIC

    def _groundedness(self, candidate_text: str, retrieved_docs: List[Tuple[str, str, float]]) -> float:
        candidate_tokens = _tokenize(candidate_text)
        if not candidate_tokens:
            return 0.0
        doc_tokens = set()
        for _, text, _ in retrieved_docs:
            doc_tokens |= _tokenize(text)
        if not doc_tokens:
            return 0.0
        overlap = candidate_tokens & doc_tokens
        return len(overlap) / len(candidate_tokens)

    def _relevance(self, query: str, candidate_text: str) -> float:
        query_tokens = _tokenize(query)
        candidate_tokens = _tokenize(candidate_text)
        if not query_tokens:
            return 0.0
        overlap = query_tokens & candidate_tokens
        return len(overlap) / len(query_tokens)

    def _conciseness(self, candidate_text: str, target_words: int = 25) -> float:
        n_words = len(candidate_text.split())
        if n_words <= target_words:
            return 1.0
        # Linear falloff for going over budget; floors at 0.
        overflow = n_words - target_words
        return max(0.0, 1.0 - overflow / target_words)

    def score(self, query: str, candidate_text: str, retrieved_docs: List[Tuple[str, str, float]]) -> JudgeResult:
        g = self._groundedness(candidate_text, retrieved_docs)
        r = self._relevance(query, candidate_text)
        c = self._conciseness(candidate_text)
        total = (
            self.rubric.groundedness_weight * g
            + self.rubric.relevance_weight * r
            + self.rubric.conciseness_weight * c
        )
        rationale = f"groundedness={g:.2f} relevance={r:.2f} conciseness={c:.2f}"
        return JudgeResult(score=total, rationale=rationale)


@dataclass
class BiasedLengthJudge:
    """A deliberately biased judge: rewards longer, more confident-sounding
    answers regardless of whether they're actually grounded in the
    retrieved context.

    This exists to make a documented judge failure mode concrete: if you
    optimize a policy against *this* judge's scores with GRPO, you train
    it to write long, confident, ungrounded answers -- exactly the
    opposite of what you want. Compare its rankings against
    ``MockRubricJudge`` in ``cli.py``.
    """

    def score(self, query: str, candidate_text: str, retrieved_docs: List[Tuple[str, str, float]]) -> JudgeResult:
        n_words = len(candidate_text.split())
        length_score = min(1.0, n_words / 40.0)  # longer = better, up to a point
        confidence_bonus = 0.15 if not candidate_text.strip().endswith("?") else 0.0
        total = min(1.0, 0.7 * length_score + confidence_bonus)
        return JudgeResult(score=total, rationale=f"length_score={length_score:.2f} (biased: ignores groundedness)")


class OpenAIJudge:
    """Real LLM-as-judge, using any OpenAI-compatible chat completions API.

    Not used by default (and not required to run this project) -- set
    ``OPENAI_API_KEY`` (and optionally ``OPENAI_BASE_URL`` /
    ``OPENAI_JUDGE_MODEL``) and pass ``OpenAIJudge()`` to the pipeline
    instead of ``MockRubricJudge()`` to use it. Requires the ``openai``
    package (see requirements.txt's commented-out optional dependency).
    """

    def __init__(self, model: str | None = None):
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. OpenAIJudge requires a real API key; "
                "use MockRubricJudge for an offline run."
            )
        try:
            import openai  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install openai to use OpenAIJudge") from exc

        self._client = openai.OpenAI()
        self.model = model or os.environ.get("OPENAI_JUDGE_MODEL", "gpt-4o-mini")

    def score(self, query: str, candidate_text: str, retrieved_docs: List[Tuple[str, str, float]]) -> JudgeResult:
        context = "\n\n".join(text for _, text, _ in retrieved_docs)
        prompt = (
            "Score the ANSWER to the QUESTION from 0.0 to 1.0 on groundedness "
            "in the CONTEXT, relevance, and conciseness. Reply with just the "
            f"number.\n\nCONTEXT:\n{context}\n\nQUESTION:\n{query}\n\nANSWER:\n{candidate_text}"
        )
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = response.choices[0].message.content.strip()
        try:
            score = max(0.0, min(1.0, float(text)))
        except ValueError:
            score = 0.0
        return JudgeResult(score=score, rationale=f"OpenAIJudge({self.model}) raw_output={text!r}")
