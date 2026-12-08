from dataclasses import dataclass
import math
from pathlib import Path
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_UPPER_ISO_KR_RE = re.compile(r"\bKR\b|\+82\d")
_UPPER_ISO_MY_RE = re.compile(r"\bMY\b|\+60\d")
_CONTEXT_MY_RE = re.compile(r"\b(?:ke|di|tujuan|koridor|negara)\s+my\b", re.IGNORECASE)
_CONTEXT_KR_RE = re.compile(r"\b(?:ke|di|tujuan|koridor|negara)\s+kr\b", re.IGNORECASE)

_STOPWORDS = {
    "dan", "atau", "yang", "di", "ke", "dari", "untuk", "dengan", "pada",
    "ini", "itu", "ada", "adalah", "tidak", "bisa", "apa", "bagaimana",
    "berapa", "saya", "kami", "anda", "nya", "ya", "kak", "min", "admin",
    "dong", "kok", "sih", "aja", "saja", "kalau", "kalo", "mau", "tolong",
    "apakah", "bolehkah", "gimana", "kirim", "pengiriman", "paket",
}

_GENERIC_QUERY_TOKENS = {
    "boleh", "aman", "regulasi", "dilarang", "diperbolehkan", "aturan", "syarat",
    "barang", "kargo", "jastip", "internasional", "luar", "negeri", "indonesia",
    "korea", "selatan", "malaysia", "masuk", "lewat", "udara", "reguler",
}

# Note: lowercase "my" is intentionally excluded here to avoid colliding with English "my"
_KOREA_MARKERS = {
    "korea", "korsel", "seoul", "busan", "incheon", "ansan",
    "suwon", "daegu", "gangnam", "hongdae", "dongdaemun", "mapo", "kcs", "apqa",
}
_MALAYSIA_MARKERS = {
    "malaysia", "kl", "kuala", "lumpur", "penang", "johor", "bahru",
    "melaka", "selangor", "putrajaya", "shah", "alam", "ipoh", "perak",
    "kuching", "kastam", "jkdm", "kkm", "npra", "maqis",
}

_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    **{k: ("korea", "selatan") for k in _KOREA_MARKERS if k != "korea"},
    **{m: ("malaysia",) for m in _MALAYSIA_MARKERS if m != "malaysia"},
    "nyampe": ("estimasi", "waktu", "sampai"),
    "nyampenya": ("estimasi", "waktu", "sampai"),
    "sampe": ("estimasi", "waktu", "sampai"),
    "sampenya": ("estimasi", "waktu", "sampai"),
    "lama": ("estimasi", "waktu", "hari", "kerja"),
    "durasi": ("estimasi", "waktu", "hari"),
    "ongkir": ("tarif", "ongkir", "biaya"),
    "ongkirnya": ("tarif", "ongkir", "biaya"),
    "ongkos": ("tarif", "ongkir", "biaya"),
    "biaya": ("tarif", "ongkir", "biaya"),
    "biayanya": ("tarif", "ongkir", "biaya"),
    "harga": ("tarif", "biaya"),
    "sambel": ("sambal",),
    "powerbank": ("power", "bank", "baterai", "lithium"),
    "skincare": ("kosmetik", "skincare"),
    "sunscreen": ("kosmetik", "skincare", "sunscreen"),
    "serum": ("kosmetik", "skincare", "serum"),
    "makeup": ("kosmetik", "skincare"),
    "vape": ("vape", "rokok", "elektrik"),
    "pod": ("vape", "rokok", "elektrik"),
    "liquid": ("liquid", "cairan"),
    "kw": ("kw", "palsu", "tiruan"),
    "vakum": ("vakum", "kemasan", "kaleng"),
}


@dataclass(frozen=True)
class DocumentChunk:
    content: str
    source: str
    score: float = 0.0


def _detect_corridors(text: str) -> tuple[bool, bool]:
    tokens = set(_TOKEN_RE.findall(text.lower()))
    mentions_kr = bool(tokens & _KOREA_MARKERS) or bool(_UPPER_ISO_KR_RE.search(text)) or bool(_CONTEXT_KR_RE.search(text))
    mentions_my = bool(tokens & _MALAYSIA_MARKERS) or bool(_UPPER_ISO_MY_RE.search(text)) or bool(_CONTEXT_MY_RE.search(text))
    return mentions_kr, mentions_my


def _tokenize(text: str, *, expand_aliases: bool = False) -> list[str]:
    raw_tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]
    if not expand_aliases:
        return raw_tokens
    seen: list[str] = list(raw_tokens)
    present = set(raw_tokens)
    for tok in raw_tokens:
        for alias in _QUERY_ALIASES.get(tok, ()):
            if alias not in _STOPWORDS and alias not in present:
                seen.append(alias)
                present.add(alias)
    if _UPPER_ISO_KR_RE.search(text) or _CONTEXT_KR_RE.search(text):
        for alias in ("korea", "selatan"):
            if alias not in present:
                seen.append(alias)
                present.add(alias)
    if _UPPER_ISO_MY_RE.search(text) or _CONTEXT_MY_RE.search(text):
        if "malaysia" not in present:
            seen.append("malaysia")
            present.add("malaysia")
    return seen


class CorpusRetriever:
    """Lightweight TF-IDF retriever with alias expansion, OOV penalty, and hard corridor isolation."""

    def __init__(self, chunks: list[DocumentChunk], min_score: float = 0.08, index_texts: list[str] | None = None):
        self._chunks = chunks
        self._min_score = min_score
        texts_for_index = index_texts if index_texts is not None and len(index_texts) == len(chunks) else [c.content for c in chunks]
        doc_tokens = [_tokenize(t, expand_aliases=False) for t in texts_for_index]
        self._doc_token_sets = [set(toks) for toks in doc_tokens]
        n = len(doc_tokens)
        df: dict[str, int] = {}
        for tokens in doc_tokens:
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        self._idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()} if n else {}
        self._oov_idf = (math.log(n + 1) + 1.5) if n else 1.5
        self._doc_vecs = [self._tfidf(tokens, is_query=False) for tokens in doc_tokens]

    @classmethod
    def from_default_corpus(cls) -> "CorpusRetriever":
        corpus_dir = Path(__file__).parent / "corpus"
        chunks: list[DocumentChunk] = []
        index_texts: list[str] = []
        for md_file in sorted(corpus_dir.glob("*.md")):
            raw = md_file.read_text(encoding="utf-8").strip()
            if not raw:
                continue
            parts = raw.split("\n## ")
            header_block = parts[0].strip()
            h1_line = next((ln.strip() for ln in header_block.splitlines() if ln.strip().startswith("# ")), "")
            corridor_tag = (
                "korea selatan kr" if "korea" in md_file.name.lower()
                else ("malaysia my" if "malaysia" in md_file.name.lower() else "faq operasional go saudagar")
            )
            if len(parts) == 1:
                chunks.append(DocumentChunk(content=header_block, source=md_file.name))
                index_texts.append(f"{corridor_tag}\n{header_block}")
                continue
            for sec in parts[1:]:
                sec_clean = sec.strip()
                if not sec_clean:
                    continue
                body = f"{h1_line}\n## {sec_clean}" if h1_line else f"## {sec_clean}"
                chunks.append(DocumentChunk(content=body, source=md_file.name))
                # Index section body + compact tag without repeating verbose H1 boilerplate across all chunks
                index_texts.append(f"{corridor_tag}\n## {sec_clean}")
        return cls(chunks=chunks, index_texts=index_texts)

    def _tfidf(self, tokens: list[str], *, is_query: bool = False) -> dict[str, float]:
        if not tokens:
            return {}
        tf: dict[str, float] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0.0) + 1.0
        default_idf = self._oov_idf if is_query else 1.0
        return {tok: (cnt / len(tokens)) * self._idf.get(tok, default_idf) for tok, cnt in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(v * b.get(k, 0.0) for k, v in a.items())
        denom = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return dot / denom if denom else 0.0

    def retrieve(self, query: str, top_k: int = 3, *, context_hint: str = "") -> list[DocumentChunk]:
        limit = max(0, top_k)
        if limit == 0:
            return []

        mentions_kr, mentions_my = _detect_corridors(query)
        if not mentions_kr and not mentions_my and context_hint:
            mentions_kr, mentions_my = _detect_corridors(context_hint)

        q_tokens = _tokenize(query, expand_aliases=True)
        if not q_tokens:
            return []
        q_vec = self._tfidf(q_tokens, is_query=True)
        specific_q_tokens = {t for t in q_tokens if t not in _GENERIC_QUERY_TOKENS}

        scored: list[DocumentChunk] = []
        for c, d_vec, d_tokset in zip(self._chunks, self._doc_vecs, self._doc_token_sets):
            src = c.source.lower()
            # Hard-exclude opposite country's regulation file when query targets a single corridor
            if mentions_kr and not mentions_my and "malaysia" in src:
                continue
            if mentions_my and not mentions_kr and "korea" in src:
                continue

            # If query contains specific non-generic terms (e.g. "australia", "taiwan", "parfum"),
            # require at least one specific token overlap so OOV countries never match generic words.
            if specific_q_tokens and not (specific_q_tokens & d_tokset):
                continue

            base_score = self._cosine(q_vec, d_vec)
            multiplier = 1.0
            if mentions_kr and not mentions_my and "korea" in src:
                multiplier = 1.25
            elif mentions_my and not mentions_kr and "malaysia" in src:
                multiplier = 1.25

            adj_score = base_score * multiplier
            if adj_score >= self._min_score:
                scored.append(DocumentChunk(content=c.content, source=c.source, score=round(adj_score, 4)))

        if not scored:
            return []
        ranked = sorted(scored, key=lambda c: c.score, reverse=True)
        cutoff = max(self._min_score, ranked[0].score * 0.42)
        return [c for c in ranked if c.score >= cutoff][:limit]
