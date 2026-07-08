"""Group-relative advantage computation, the core mechanic of GRPO.

Classic PPO needs a learned value function to estimate a baseline for
computing advantages. GRPO's simplification: sample a *group* of
candidate outputs for the same prompt, score each one (with any reward
source -- a verifier, a rule, or, as here, an LLM judge), and normalize
each score against the group's own mean and standard deviation. No value
network required, and the reward source is a pluggable black box as far
as this function is concerned.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import List


@dataclass
class ScoredCandidate:
    strategy: str
    text: str
    reward: float
    advantage: float = 0.0


def compute_group_relative_advantages(rewards: List[float], eps: float = 1e-6) -> List[float]:
    """Standardize a group of scalar rewards to zero-mean, unit-variance
    advantages: ``(reward - group_mean) / (group_std + eps)``.

    A group of exactly one candidate has no meaningful "relative to what",
    so it's defined to have advantage 0.0.
    """
    if len(rewards) <= 1:
        return [0.0 for _ in rewards]

    mean = statistics.fmean(rewards)
    std = statistics.pstdev(rewards)
    return [(r - mean) / (std + eps) for r in rewards]
