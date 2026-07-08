"""The scoring rubric an LLM-as-judge is asked to apply.

Kept explicit and structured (rather than a single opaque "rate this 1-10"
prompt) because the article this project is based on specifically flags
that hand-written reward functions break for open-ended tasks and that
judges have known biases -- an explicit rubric with named, independently
weighted criteria is both easier to audit and easier to reason about
which bias might be creeping in (see ``BiasedLengthJudge`` in
``scorer.py`` for a concrete example: a judge that overweights length).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rubric:
    """Weights must sum to 1.0; each criterion contributes a [0, 1] score."""

    groundedness_weight: float = 0.5   # does the answer's content actually appear in the retrieved context?
    relevance_weight: float = 0.3      # does the answer address the query?
    conciseness_weight: float = 0.2    # is the answer focused rather than padded?

    def __post_init__(self) -> None:
        total = self.groundedness_weight + self.relevance_weight + self.conciseness_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Rubric weights must sum to 1.0, got {total}")


DEFAULT_RUBRIC = Rubric()
