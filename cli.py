#!/usr/bin/env python3
"""End-to-end demo: retrieve -> generate a candidate group -> judge -> GRPO advantages.

Usage:
    python cli.py
    python cli.py --query "How does the mitochondria relate to photosynthesis?"
    python cli.py --show-biased-judge
"""

from __future__ import annotations

import argparse
from typing import List

from grpo.advantage import ScoredCandidate, compute_group_relative_advantages
from grpo.trainer_stub import policy_update_signals
from judge.scorer import BiasedLengthJudge, MockRubricJudge
from rag.pipeline import generate_candidate_group
from rag.retriever import TfidfRetriever

DEFAULT_QUERY = "What does the mitochondria do in a cell?"


def run(query: str, judge, retriever: TfidfRetriever) -> List[ScoredCandidate]:
    retrieved = retriever.retrieve(query, top_k=2)
    candidates = generate_candidate_group(query, retriever)

    scored = []
    for c in candidates:
        result = judge.score(query, c.text, retrieved)
        scored.append(ScoredCandidate(strategy=c.strategy, text=c.text, reward=result.score))

    advantages = compute_group_relative_advantages([sc.reward for sc in scored])
    for sc, adv in zip(scored, advantages):
        sc.advantage = adv
    return scored


def print_report(title: str, scored: List[ScoredCandidate]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'strategy':<18} {'reward':>8} {'advantage':>10}   answer")
    print("-" * 100)
    for sc in sorted(scored, key=lambda x: x.reward, reverse=True):
        preview = sc.text if len(sc.text) <= 60 else sc.text[:57] + "..."
        print(f"{sc.strategy:<18} {sc.reward:>8.3f} {sc.advantage:>10.3f}   {preview}")

    print("\npolicy update signals:")
    for sig in policy_update_signals(scored):
        print(f"  {sig.strategy:<18} advantage={sig.advantage:>7.3f}  -> {sig.direction}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--show-biased-judge", action="store_true",
                         help="also score the same group with a deliberately biased judge, for comparison")
    args = parser.parse_args()

    retriever = TfidfRetriever()

    scored = run(args.query, MockRubricJudge(), retriever)
    print_report("MockRubricJudge (groundedness + relevance + conciseness)", scored)

    if args.show_biased_judge:
        biased = run(args.query, BiasedLengthJudge(), retriever)
        print_report("BiasedLengthJudge (rewards length, ignores groundedness)", biased)
        print(
            "\nNotice how the biased judge ranks 'grounded_verbose' or even "
            "'hallucinated' competitively with 'grounded_concise' just for being "
            "longer -- training a policy against this judge with GRPO would "
            "reinforce verbose, potentially ungrounded answers."
        )


if __name__ == "__main__":
    main()
