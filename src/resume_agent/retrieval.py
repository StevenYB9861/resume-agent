"""Hybrid retrieval: embeddings + BM25, merged with reciprocal rank fusion."""

import math
import re
from collections import Counter

from .schemas import Record

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")

# Words that appear in almost every posting and say nothing about fit.
STOPWORDS = frozenset(
    "a an and are as at be by can for from in into is it of on or our that the through to "
    "we who will with you your intern internship role student looking".split()
)


def tokenize(text: str) -> list[str]:
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(text)]
    return [token for token in tokens if token not in STOPWORDS]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Vectors must have the same dimension.")
    norms = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right)) / norms if norms else 0.0


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        if not texts:
            raise ValueError("BM25 needs at least one document.")
        self.k1, self.b = k1, b
        tokens = [tokenize(text) for text in texts]
        self.lengths = [len(document) for document in tokens]
        self.average_length = sum(self.lengths) / len(tokens) or 1.0
        self.term_frequencies = [Counter(document) for document in tokens]
        self.document_frequency = Counter(term for document in tokens for term in set(document))

    def score(self, query: str, index: int) -> float:
        total = 0.0
        count = len(self.lengths)
        length_factor = 1 - self.b + self.b * self.lengths[index] / self.average_length
        for term in tokenize(query):
            frequency = self.term_frequencies[index][term]
            if not frequency:
                continue
            containing = self.document_frequency[term]
            idf = math.log(1 + (count - containing + 0.5) / (containing + 0.5))
            total += idf * frequency * (self.k1 + 1) / (frequency + self.k1 * length_factor)
        return total


def reciprocal_rank_fusion(rankings: list[list[str]], rrf_k: int = 60) -> list[str]:
    """Combine rank positions, because cosine and BM25 scores are not comparable."""
    scores: Counter = Counter()
    for ranking in rankings:
        for rank, source_id in enumerate(ranking, start=1):
            scores[source_id] += 1 / (rrf_k + rank)
    return sorted(scores, key=lambda source_id: (-scores[source_id], source_id))


class Retriever:
    """Search over verified records. Embeddings are created only if hybrid search is used."""

    def __init__(self, records: list[Record], model, use_context: bool = False):
        if not records:
            raise ValueError("At least one verified record is needed.")
        self.records = {record.source_id: record for record in records}
        if len(self.records) != len(records):
            raise ValueError("Every record needs a unique source_id.")
        self.model = model
        self.ids = list(self.records)
        # Generated context may help search. It is never passed on as evidence.
        self.texts = [
            f"{model.describe_for_search(record, records)}\n\n{record.as_text()}"
            if use_context else record.as_text()
            for record in records
        ]
        self.bm25 = BM25Index(self.texts)
        self._vectors: list[list[float]] | None = None

    def lexical(self, query: str) -> list[str]:
        """Records sharing at least one meaningful term with the query, best first."""
        scores = {sid: self.bm25.score(query, i) for i, sid in enumerate(self.ids)}
        matches = [sid for sid in self.ids if scores[sid] > 0]
        return sorted(matches, key=lambda sid: (-scores[sid], sid))

    def semantic(self, query: str) -> list[str]:
        if self._vectors is None:
            self._vectors = self.model.embed(self.texts, "document")
        query_vector = self.model.embed([query], "query")[0]
        scores = {
            sid: cosine_similarity(query_vector, vector)
            for sid, vector in zip(self.ids, self._vectors)
        }
        return sorted(self.ids, key=lambda sid: (-scores[sid], sid))

    def hybrid(self, query: str) -> list[str]:
        return reciprocal_rank_fusion([self.semantic(query), self.lexical(query)])
