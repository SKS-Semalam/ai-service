from dataclasses import dataclass
import math
from pathlib import Path
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "dan", "atau", "yang", "di", "ke", "dari", "untuk", "dengan", "pada",
    "ini", "itu", "ada", "adalah", "tidak", "bisa", "apa", "bagaimana",
    "berapa", "saya", "kami", "anda", "nya", "ya",
}


@dataclass(frozen=True)
class DocumentChunk:
    content: str
    source: str
    score: float = 0.0


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class CorpusRetriever:
    """Simple TF-IDF retriever over small markdown corpus."""

    def __init__(self, chunks: list[DocumentChunk], min_score: float = 0.08):
        self._chunks = chunks
        self._min_score = min_score
        doc_tokens = [_tokenize(c.content) for c in chunks]
        n = len(doc_tokens)
        df: dict[str, int] = {}
        for tokens in doc_tokens:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()} if n else {}
        self._doc_vecs = [self._tfidf(tokens) for tokens in doc_tokens]

    @classmethod
    def from_default_corpus(cls) -> "CorpusRetriever":
        corpus_dir = Path(__file__).parent / "corpus"
        chunks: list[DocumentChunk] = []
        for md_file in sorted(corpus_dir.glob("*.md")):
            for sec in md_file.read_text(encoding="utf-8").split("\n## "):
                if sec.strip():
                    text = sec.strip() if sec.strip().startswith("#") else f"## {sec.strip()}"
                    chunks.append(DocumentChunk(content=text, source=md_file.name))
        return cls(chunks=chunks)

    def _tfidf(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf: dict[str, float] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0.0) + 1.0
        return {tok: (cnt / len(tokens)) * self._idf.get(tok, 1.0) for tok, cnt in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        denom = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return dot / denom if denom else 0.0

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        q_vec = self._tfidf(_tokenize(query))
        hits = [
            DocumentChunk(content=c.content, source=c.source, score=score)
            for c, d_vec in zip(self._chunks, self._doc_vecs)
            if (score := self._cosine(q_vec, d_vec)) >= self._min_score
        ]
        return sorted(hits, key=lambda c: c.score, reverse=True)[:top_k]
