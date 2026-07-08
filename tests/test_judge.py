from judge.scorer import BiasedLengthJudge, MockRubricJudge
from rag.pipeline import generate_candidate_group
from rag.retriever import TfidfRetriever

QUERY = "What does the mitochondria do in a cell?"


def test_mock_judge_prefers_grounded_over_hallucinated():
    retriever = TfidfRetriever()
    retrieved = retriever.retrieve(QUERY, top_k=2)
    candidates = {c.strategy: c for c in generate_candidate_group(QUERY, retriever)}
    judge = MockRubricJudge()

    grounded_score = judge.score(QUERY, candidates["grounded_concise"].text, retrieved).score
    hallucinated_score = judge.score(QUERY, candidates["hallucinated"].text, retrieved).score
    off_topic_score = judge.score(QUERY, candidates["off_topic"].text, retrieved).score

    assert grounded_score > hallucinated_score
    assert hallucinated_score > off_topic_score


def test_mock_judge_score_bounded():
    retriever = TfidfRetriever()
    retrieved = retriever.retrieve(QUERY, top_k=2)
    judge = MockRubricJudge()
    result = judge.score(QUERY, "the mitochondria produces atp", retrieved)
    assert 0.0 <= result.score <= 1.0


def test_biased_judge_ignores_groundedness():
    retriever = TfidfRetriever()
    candidates = {c.strategy: c for c in generate_candidate_group(QUERY, retriever)}
    retrieved = retriever.retrieve(QUERY, top_k=2)
    judge = BiasedLengthJudge()

    verbose_score = judge.score(QUERY, candidates["grounded_verbose"].text, retrieved).score
    concise_score = judge.score(QUERY, candidates["grounded_concise"].text, retrieved).score

    # The biased judge should reward the longer answer even though it is
    # not more correct -- that's the point of this fixture.
    assert verbose_score >= concise_score
