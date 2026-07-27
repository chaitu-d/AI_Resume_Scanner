"""Section chunking and a hybrid (BM25 + dense) resume index.

The dense side uses a hashing-based vector as a dependency-free stand-in for a real
embedding model. Replace `embed()` with a call to a real embedding API for production.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from .models import Candidate, ResumeChunk, RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#/-]*")

# Generic words that must NOT count as evidence of a specific requirement.
# Without this, requirement text like "AWS cloud experience" would match any resume
# line containing "and"/"experience"/"with".
STOPWORDS = {
    "and", "or", "the", "a", "an", "with", "on", "in", "of", "for", "to", "at",
    "by", "is", "are", "be", "as", "from", "into", "our", "you", "your",
    "experience", "experienced", "strong", "hands", "hand", "year", "years",
    "plus", "using", "use", "ability", "able", "knowledge", "working", "work",
    "proven", "demonstrated", "understanding", "familiarity", "familiar",
    "requirements", "requirement", "required", "must", "have", "having", "solid",
    "excellent", "good", "great", "prior", "related", "relevant", "e.g", "eg",
    "designing", "operating", "building", "production",
}


def content_terms(text: str) -> set[str]:
    """Meaningful tokens for evidence matching (stopwords and 1-char tokens removed)."""
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}


# Headings that mark the start of a resume section.
_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("summary", re.compile(r"^\s*(summary|profile|objective|about)\b", re.I)),
    ("experience", re.compile(r"^\s*(experience|employment|work history|professional)\b", re.I)),
    ("skills", re.compile(r"^\s*(skills|technologies|technical skills|tech stack)\b", re.I)),
    ("education", re.compile(r"^\s*(education|academics)\b", re.I)),
    ("projects", re.compile(r"^\s*(projects|portfolio|open source)\b", re.I)),
    ("certifications", re.compile(r"^\s*(certifications?|licenses?)\b", re.I)),
]

_DATE_RE = re.compile(
    r"(\b\w{3,9}\.?\s?\d{4}\b|\b\d{4}\b)\s*[-–—to]+\s*(present|current|\b\w{3,9}\.?\s?\d{4}\b|\b\d{4}\b)",
    re.I,
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def embed(text: str, dims: int = 256) -> list[float]:
    """Dependency-free hashing embedding.

    Not semantically strong like a trained model, but gives the dense channel
    something to fuse with BM25 in the offline demo. Swap for a real embedder.
    """
    vec = [0.0] * dims
    tokens = tokenize(text)
    if not tokens:
        return vec
    for tok in tokens:
        h = hash(tok)
        idx = h % dims
        sign = 1.0 if (h >> 32) & 1 else -1.0
        vec[idx] += sign
        # A second bucket per token adds a little resolution.
        vec[(h // dims) % dims] += sign * 0.5
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _detect_section(line: str) -> str | None:
    for name, pat in _SECTION_PATTERNS:
        if pat.match(line):
            return name
    return None


def chunk_resume(candidate: Candidate) -> list[ResumeChunk]:
    """Split a resume into section-level chunks (README section 3.1)."""
    lines = candidate.raw_text.splitlines()
    chunks: list[ResumeChunk] = []
    current_section = "summary"
    buffer: list[str] = []
    idx = 0

    def flush() -> None:
        nonlocal buffer, idx
        text = "\n".join(buffer).strip()
        if text:
            dates_match = _DATE_RE.search(text)
            chunks.append(
                ResumeChunk(
                    candidate_id=candidate.candidate_id,
                    section_type=current_section,
                    text=text,
                    dates=dates_match.group(0) if dates_match else None,
                    chunk_id=f"{candidate.candidate_id}:{idx}",
                )
            )
            idx += 1
        buffer = []

    for line in lines:
        section = _detect_section(line)
        if section:
            flush()
            current_section = section
            continue
        buffer.append(line)
    flush()

    # Fallback: if nothing chunked (e.g. no headings), keep the whole resume.
    if not chunks:
        chunks.append(
            ResumeChunk(
                candidate_id=candidate.candidate_id,
                section_type="other",
                text=candidate.raw_text.strip(),
                chunk_id=f"{candidate.candidate_id}:0",
            )
        )
    return chunks


class HybridIndex:
    """A hybrid index combining BM25 (sparse) and hashing embeddings (dense).

    BM25 nails exact tokens (certs, tools, acronyms); the dense channel catches
    paraphrase. Results from the two channels are fused via reciprocal rank fusion.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[ResumeChunk] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_freq: dict[str, int] = defaultdict(int)
        self._term_freq: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._avg_len: float = 0.0
        self._dense: list[list[float]] = []
        self._by_candidate: dict[str, list[int]] = defaultdict(list)

    def add(self, chunks: list[ResumeChunk]) -> None:
        for chunk in chunks:
            doc_idx = len(self.chunks)
            self.chunks.append(chunk)
            self._by_candidate[chunk.candidate_id].append(doc_idx)

            tokens = tokenize(chunk.text)
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._term_freq.append(tf)
            self._doc_len.append(len(tokens))
            for term in tf:
                self._doc_freq[term] += 1
            self._dense.append(embed(chunk.text))

    def finalize(self) -> None:
        self._avg_len = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0

    @property
    def candidate_ids(self) -> list[str]:
        return list(self._by_candidate.keys())

    def _idf(self, term: str) -> float:
        n = len(self.chunks)
        df = self._doc_freq.get(term, 0)
        # BM25 idf with +0.5 smoothing; clamp to non-negative.
        return max(0.0, math.log((n - df + 0.5) / (df + 0.5) + 1.0))

    def _bm25_scores(self, query: str, doc_ids: list[int]) -> dict[int, float]:
        q_terms = tokenize(query)
        scores: dict[int, float] = {}
        for doc_idx in doc_ids:
            tf = self._term_freq[doc_idx]
            dl = self._doc_len[doc_idx] or 1
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = self._idf(term)
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self._avg_len or 1))
                score += idf * (freq * (self.k1 + 1)) / denom
            if score > 0:
                scores[doc_idx] = score
        return scores

    def _dense_scores(self, query: str, doc_ids: list[int]) -> dict[int, float]:
        q_vec = embed(query)
        return {doc_idx: cosine(q_vec, self._dense[doc_idx]) for doc_idx in doc_ids}

    @staticmethod
    def _rank(scores: dict[int, float]) -> dict[int, int]:
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return {doc_idx: rank for rank, (doc_idx, _) in enumerate(ordered)}

    def search(
        self,
        queries: list[str],
        candidate_id: str | None = None,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Multi-query hybrid search with reciprocal rank fusion (README 3.2)."""
        doc_ids = (
            self._by_candidate.get(candidate_id, [])
            if candidate_id
            else list(range(len(self.chunks)))
        )
        if not doc_ids:
            return []

        fused: dict[int, float] = defaultdict(float)
        for query in queries:
            for scores in (self._bm25_scores(query, doc_ids), self._dense_scores(query, doc_ids)):
                if not scores:
                    continue
                for doc_idx, rank in self._rank(scores).items():
                    fused[doc_idx] += 1.0 / (rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [RetrievedChunk(chunk=self.chunks[i], score=s) for i, s in ranked]


def build_hybrid_index(candidates: list[Candidate]) -> HybridIndex:
    index = HybridIndex()
    for candidate in candidates:
        index.add(chunk_resume(candidate))
    index.finalize()
    return index
