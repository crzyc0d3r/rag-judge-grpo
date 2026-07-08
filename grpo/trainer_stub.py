"""Illustrates how judge-derived advantages would drive a policy update.

This is deliberately *not* a real training loop -- there is no neural
network policy here to update gradients on. What it does show, concretely,
is the plumbing GRPO relies on: candidates -> judge rewards -> group-relative
advantages -> a per-candidate training signal, where a positive advantage
means "reinforce this output" and a negative one means "suppress it".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .advantage import ScoredCandidate


@dataclass
class TrainingSignal:
    strategy: str
    advantage: float
    direction: str  # "reinforce" | "suppress" | "neutral"


def policy_update_signals(scored_candidates: List[ScoredCandidate]) -> List[TrainingSignal]:
    signals = []
    for c in scored_candidates:
        if c.advantage > 0.05:
            direction = "reinforce"
        elif c.advantage < -0.05:
            direction = "suppress"
        else:
            direction = "neutral"
        signals.append(TrainingSignal(strategy=c.strategy, advantage=c.advantage, direction=direction))
    return signals
