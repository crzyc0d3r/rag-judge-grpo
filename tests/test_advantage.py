import statistics

from grpo.advantage import compute_group_relative_advantages
from grpo.trainer_stub import TrainingSignal, policy_update_signals
from grpo.advantage import ScoredCandidate


def test_advantages_are_zero_mean():
    rewards = [0.9, 0.6, 0.3, 0.1]
    advantages = compute_group_relative_advantages(rewards)
    assert abs(statistics.fmean(advantages)) < 1e-9


def test_single_candidate_group_has_zero_advantage():
    assert compute_group_relative_advantages([0.7]) == [0.0]


def test_highest_reward_gets_highest_advantage():
    rewards = [0.9, 0.6, 0.3, 0.1]
    advantages = compute_group_relative_advantages(rewards)
    assert advantages[0] == max(advantages)
    assert advantages[-1] == min(advantages)


def test_policy_update_signals_directions():
    candidates = [
        ScoredCandidate(strategy="good", text="x", reward=0.9, advantage=1.2),
        ScoredCandidate(strategy="bad", text="y", reward=0.1, advantage=-1.2),
        ScoredCandidate(strategy="mid", text="z", reward=0.5, advantage=0.0),
    ]
    signals = policy_update_signals(candidates)
    directions = {s.strategy: s.direction for s in signals}
    assert directions["good"] == "reinforce"
    assert directions["bad"] == "suppress"
    assert directions["mid"] == "neutral"
