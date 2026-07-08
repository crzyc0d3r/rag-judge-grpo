"""A minimal TF-IDF retriever over ``rag.corpus.DOCUMENTS``.

Deliberately simple (pure Python, no numpy/sklearn) -- swap in a real
vector index without touching anything downstream, since everything
after retrieval only depends on the ``List[Tuple[doc_id, text, score]]``
shape returned by ``retrieve()``.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

from .corpus import DOCUMENTS


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfRetriever:
    def __init__(self, documents: Dict[str, str] = DOCUMENTS):
        self.documents = documents
        self._doc_tokens = {doc_id: _tokenize(text) for doc_id, text in documents.items()}
        self._doc_freq = self._build_doc_freq()

    def _build_doc_freq(self) -> Counter:
        df: Counter = Counter()
        for tokens in self._doc_tokens.values():
            df.update(set(tokens))
        return df

    def _idf(self, term: str) -> float:
        n_docs = len(self.documents)
        df = self._doc_freq.get(term, 0)
        return math.log((n_docs + 1) / (df + 1)) + 1.0

    def _tfidf_vector(self, tokens: List[str]) -> Dict[str, float]:
        tf = Counter(tokens)
        return {term: count * self._idf(term) for term, count in tf.items()}

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        common = set(a) & set(b)
        dot = sum(a[t] * b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in a.values())) or 1.0
        norm_b = math.sqrt(sum(v * v for v in b.values())) or 1.0
        return dot / (norm_a * norm_b)

    def retrieve(self, query: str, top_k: int = 2) -> List[Tuple[str, str, float]]:
        query_vec = self._tfidf_vector(_tokenize(query))
        scored = []
        for doc_id, tokens in self._doc_tokens.items():
            doc_vec = self._tfidf_vector(tokens)
            score = self._cosine(query_vec, doc_vec)
            scored.append((doc_id, self.documents[doc_id], score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[:top_k]
