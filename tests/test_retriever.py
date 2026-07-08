from rag.retriever import TfidfRetriever


def test_retriever_finds_relevant_doc():
    retriever = TfidfRetriever()
    results = retriever.retrieve("What does the mitochondria do?", top_k=2)
    assert len(results) == 2
    top_doc_id, top_text, top_score = results[0]
    assert "mitochondria" in top_text.lower()
    assert top_score > 0


def test_retriever_scores_are_sorted_descending():
    retriever = TfidfRetriever()
    results = retriever.retrieve("photosynthesis chloroplast", top_k=5)
    scores = [s for _, _, s in results]
    assert scores == sorted(scores, reverse=True)
