"""Retrieval helpers and the agentic reflect-and-retry loop (README section 3.3).

Also holds the small deterministic "tools" the agent can call: real years-of-
experience from dates, and title normalization.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field

from .indexing import HybridIndex, content_terms, tokenize
from .models import JobSpec, Requirement, RetrievedChunk

# ---------------------------------------------------------------------------
# Helper tools (README 3.3 step 4)
# ---------------------------------------------------------------------------

_MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec",
        ],
        start=1,
    )
}
_DATE_RANGE_RE = re.compile(
    r"(?P<sm>\w{3,9})?\.?\s*(?P<sy>\d{4})\s*[-–—to]+\s*"
    r"(?P<present>present|current)?(?P<em>\w{3,9})?\.?\s*(?P<ey>\d{4})?",
    re.I,
)


def _parse_point(month: str | None, year: str | None, *, is_end: bool) -> _dt.date | None:
    if not year:
        return None
    m = 1
    if month:
        m = _MONTHS.get(month[:3].lower(), 1)
    try:
        return _dt.date(int(year), m, 1)
    except ValueError:
        return None


def date_math(text: str, today: _dt.date | None = None) -> float:
    """Compute real (non-overlapping) years of experience from date ranges in text.

    Don't trust "5+ years" claims — derive it from the actual role dates.
    """
    today = today or _dt.date.today()
    intervals: list[tuple[_dt.date, _dt.date]] = []
    for match in _DATE_RANGE_RE.finditer(text):
        start = _parse_point(match.group("sm"), match.group("sy"), is_end=False)
        if not start:
            continue
        if match.group("present"):
            end = today
        else:
            end = _parse_point(match.group("em"), match.group("ey"), is_end=True) or start
        if end < start:
            start, end = end, start
        intervals.append((start, end))

    if not intervals:
        return 0.0

    # Merge overlapping intervals so concurrent roles aren't double counted.
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))

    days = sum((end - start).days for start, end in merged)
    return round(days / 365.25, 1)


_TITLE_NORMALIZERS = [
    (re.compile(r"\b(sr\.?|senior)\b", re.I), "senior"),
    (re.compile(r"\b(jr\.?|junior)\b", re.I), "junior"),
    (re.compile(r"\bswe\b", re.I), "software engineer"),
    (re.compile(r"\bsde\b", re.I), "software engineer"),
    (re.compile(r"\bml\b", re.I), "machine learning"),
    (re.compile(r"\b(dev|developer)\b", re.I), "engineer"),
    (re.compile(r"\b(i{1,3}|iv|v|\d+)\b", re.I), ""),  # drop level suffixes
]


def dedupe_titles(title: str) -> str:
    """Normalize job titles so 'SWE II' ~= 'Software Engineer'."""
    out = title.lower()
    for pat, repl in _TITLE_NORMALIZERS:
        out = pat.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


# Verbs that signal a candidate actually DID something (demonstrated), as opposed to
# a bare keyword in a skills list (named). Used to resist keyword stuffing.
ACTION_VERBS = {
    "built", "build", "building", "developed", "develop", "designed", "design",
    "architected", "led", "lead", "managed", "manage", "mentored", "deployed",
    "deploy", "implemented", "implement", "migrated", "migrate", "optimized",
    "optimize", "owned", "own", "created", "engineered", "scaled", "drove",
    "ran", "wrote", "delivered", "launched", "maintained", "integrated",
    "automated", "tuned", "reduced", "improved", "processing", "processed",
    "collaborated", "operated", "set", "wrote",
}


def chunk_demonstrates(query_terms: set[str], chunk_text: str, section_type: str) -> bool:
    """True if the chunk *demonstrates* a requirement, not just names it.

    Demonstration = a query term co-occurs with an action verb on the same line
    inside an experience/projects/summary section. A term appearing only in a
    skills list (or repeated without context) counts as WEAK, not demonstrated.
    """
    if section_type not in {"experience", "projects", "summary"}:
        return False
    for line in chunk_text.splitlines():
        tokens = set(tokenize(line))
        if (query_terms & tokens) and (ACTION_VERBS & tokens):
            return True
    return False


# ---------------------------------------------------------------------------
# Agentic retrieval loop
# ---------------------------------------------------------------------------


@dataclass
class RequirementEvidence:
    requirement: Requirement
    chunks: list[RetrievedChunk] = field(default_factory=list)
    sufficient: bool = False
    attempts: int = 0


@dataclass
class AgenticRetrievalResult:
    candidate_id: str
    evidence: dict[str, RequirementEvidence] = field(default_factory=dict)
    retrieval_gaps: list[str] = field(default_factory=list)
    years_experience: float = 0.0


def _is_sufficient(requirement: Requirement, chunks: list[RetrievedChunk]) -> bool:
    """Reflect: do the chunks actually confirm the requirement, or just mention it?

    Heuristic proxy for an LLM reflection step: require that a query term is
    *demonstrated* (co-occurs with an action verb in real experience), not merely
    named in a skills list.
    """
    if not chunks:
        return False
    query_terms = set()
    for q in requirement.all_queries():
        query_terms.update(content_terms(q))
    for retrieved in chunks:
        if chunk_demonstrates(query_terms, retrieved.chunk.text, retrieved.chunk.section_type):
            return True
    return False


def _rewrite_queries(requirement: Requirement, attempt: int) -> list[str]:
    """Broaden/vary the queries on retry (synonyms, individual tokens)."""
    base = requirement.all_queries()
    if attempt == 0:
        return base
    if attempt == 1:
        # Fall back to individual salient tokens across all variants.
        tokens: list[str] = []
        for q in base:
            tokens.extend(t for t in tokenize(q) if len(t) > 2)
        return list(dict.fromkeys(tokens)) or base
    # Last resort: the raw requirement text only.
    return [requirement.req]


def agentic_retrieve(
    candidate_id: str,
    job_spec: JobSpec,
    index: HybridIndex,
    max_attempts: int = 3,
    top_k: int = 4,
) -> AgenticRetrievalResult:
    """Plan -> retrieve -> reflect -> rewrite -> gap-track (README section 3.3)."""
    result = AgenticRetrievalResult(candidate_id=candidate_id)

    # Plan: hard gates (must-haves) first, then nice-to-haves.
    ordered = list(job_spec.must_haves) + list(job_spec.nice_to_haves)

    for requirement in ordered:
        evidence = RequirementEvidence(requirement=requirement)
        for attempt in range(max_attempts):
            evidence.attempts = attempt + 1
            queries = _rewrite_queries(requirement, attempt)
            chunks = index.search(queries, candidate_id=candidate_id, top_k=top_k)
            evidence.chunks = chunks
            if _is_sufficient(requirement, chunks):
                evidence.sufficient = True
                break
        result.evidence[requirement.req] = evidence
        if not evidence.sufficient and requirement in job_spec.must_haves:
            result.retrieval_gaps.append(requirement.req)

    # Tool use: derive real years of experience from the candidate's chunks.
    full_text = "\n".join(
        index.chunks[i].text for i in index._by_candidate.get(candidate_id, [])
    )
    result.years_experience = date_math(full_text)
    return result
