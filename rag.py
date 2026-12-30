from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    source: str
    text: str


class GroundedRAG:
    def __init__(self, chunks: List[Chunk], threshold: float = 0.22):
        self.chunks = chunks
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])

    def answer(self, query: str, top_k: int = 2) -> Tuple[str, List[Chunk], float]:
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = np.argsort(scores)[::-1][:top_k]
        best_score = float(scores[top_idx[0]]) if len(top_idx) else 0.0

        top_chunks = [self.chunks[i] for i in top_idx if scores[i] > 0]
        if not top_chunks or best_score < self.threshold:
            return (
                "I don't know based on the provided documents. Please verify with an official source.",
                top_chunks,
                best_score,
            )

        lines = [f"- {c.text} [{c.source}]" for c in top_chunks]
        return "\n".join(lines), top_chunks, best_score
