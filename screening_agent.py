"""The evidence-first screening agent (README section 1).

Given a candidate's agentic-retrieval result, it produces a ScreeningResult:
per-requirement status with cited evidence, 0-5 sub-scores rolled up to 0-100, a
recommendation, and calibrated confidence. It never rewards keyword stuffing and
never rejects on "unverified" alone.
"""

from __future__ import annotations

import re

from .indexing import content_terms, tokenize
from .models import (
    JobSpec,
    RequirementFinding,
    ScreeningResult,
)
from .retrieval import AgenticRetrievalResult, RequirementEvidence, chunk_demonstrates

# Weights for rolling the 0-5 sub-scores up to a 0-100 overall.
_DIMENSION_WEIGHTS = {
    "must_have_coverage": 0.35,
    "domain_relevance": 0.15,
    "depth": 0.15,
    "impact": 0.15,
    "recency": 0.10,
    "nice_to_haves": 0.10,
}


def _score_requirement(evidence: RequirementEvidence) -> RequirementFinding:
    req = evidence.requirement.req
    if not evidence.chunks:
        return RequirementFinding(requirement=req, status="unverified", evidence=None)

    query_terms = set()
    for q in evidence.requirement.all_queries():
        query_terms.update(content_terms(q))

    best_snippet: str | None = None
    demonstrated = False
    named_only = False
    for retrieved in evidence.chunks:
        chunk = retrieved.chunk
        chunk_terms = set(tokenize(chunk.text))
        if not (query_terms & chunk_terms):
            continue
        snippet = _extract_snippet(chunk.text, query_terms)
        if chunk_demonstrates(query_terms, chunk.text, chunk.section_type):
            demonstrated = True
            best_snippet = snippet
            break
        # Term present but not demonstrated (skills list, or repeated keyword).
        named_only = True
        best_snippet = best_snippet or snippet

    if demonstrated:
        return RequirementFinding(requirement=req, status="met", evidence=best_snippet)
    if named_only:
        # Named in a skills list but never demonstrated -> WEAK -> unverified.
        return RequirementFinding(requirement=req, status="unverified", evidence=best_snippet)
    return RequirementFinding(requirement=req, status="unverified", evidence=None)


def _extract_snippet(text: str, query_terms: set[str], window: int = 160) -> str:
    """Return the sentence/line around the first matching query term."""
    lowered = text.lower()
    for term in query_terms:
        pos = lowered.find(term)
        if pos != -1:
            start = max(0, pos - window // 2)
            end = min(len(text), pos + window // 2)
            snippet = text[start:end].strip().replace("\n", " ")
            return ("…" if start > 0 else "") + snippet + ("…" if end < len(text) else "")
    return text[:window].strip().replace("\n", " ")


_IMPACT_TOKENS = {
    "%", "percent", "reduced", "increased", "improved", "saved", "grew", "cut",
    "revenue", "latency", "throughput", "users", "x", "faster", "million", "k",
}
_OWNERSHIP_TOKENS = {"led", "owned", "architected", "designed", "drove", "managed", "mentored"}


def _has_any(text: str, vocab: set[str]) -> bool:
    toks = set(tokenize(text))
    return bool(toks & vocab) or any(sym in text for sym in vocab if not sym.isalnum())


def screen_candidate(
    job_spec: JobSpec,
    retrieval: AgenticRetrievalResult,
    injection_flags: list[str],
    redacted_attributes: list[str],
    model_name: str,
    advance_threshold: int = 65,
) -> ScreeningResult:
    """Produce the strict-JSON screening result for one candidate."""
    must_findings = [
        _score_requirement(retrieval.evidence[r.req]) for r in job_spec.must_haves
    ]
    nice_findings = [
        _score_requirement(retrieval.evidence[r.req]) for r in job_spec.nice_to_haves
    ]

    n_must = len(must_findings) or 1
    met = sum(1 for f in must_findings if f.status == "met")
    not_met = sum(1 for f in must_findings if f.status == "not_met")
    coverage = met / n_must

    # Aggregate the demonstrated evidence text for depth/impact/recency signals.
    demo_text = " ".join(
        (f.evidence or "")
        for f in (must_findings + nice_findings)
        if f.status == "met"
    )

    subscores = {
        "must_have_coverage": round(coverage * 5, 2),
        "domain_relevance": _domain_score(job_spec, demo_text),
        "depth": _depth_score(retrieval.years_experience, demo_text),
        "impact": 5.0 if _has_any(demo_text, _IMPACT_TOKENS) else 2.0,
        "recency": _recency_score(retrieval),
        "nice_to_haves": (
            5.0 * sum(1 for f in nice_findings if f.status == "met") / (len(nice_findings) or 1)
        ),
    }
    overall = round(
        100 * sum(subscores[d] / 5 * w for d, w in _DIMENSION_WEIGHTS.items())
    )

    # Confidence calibration (README section 1: gaps cap confidence).
    if retrieval.retrieval_gaps:
        confidence = "low" if len(retrieval.retrieval_gaps) > 1 else "medium"
    elif coverage == 1.0:
        confidence = "high"
    else:
        confidence = "medium"

    # Recommendation. Never reject on "unverified" alone — only a genuine not_met
    # hard gate rejects.
    if not_met > 0:
        recommendation = "reject"
    elif coverage == 1.0 and overall >= advance_threshold and confidence in {"high", "medium"}:
        recommendation = "advance"
    else:
        recommendation = "maybe"

    strengths = _build_strengths(must_findings + nice_findings, retrieval, subscores)
    concerns = _build_concerns(must_findings, retrieval)

    notes = [f"years_experience≈{retrieval.years_experience}"]
    if redacted_attributes:
        notes.append("redacted_protected_attributes=" + ",".join(sorted(set(redacted_attributes))))
    notes.append(
        "subscores=" + ",".join(f"{k}:{v}" for k, v in subscores.items())
    )

    return ScreeningResult(
        candidate_id=retrieval.candidate_id,
        overall_score=int(max(0, min(100, overall))),
        recommendation=recommendation,
        must_haves=must_findings,
        strengths=strengths,
        concerns=concerns,
        unverified_gaps=[f.requirement for f in must_findings if f.status == "unverified"],
        injection_flags=injection_flags,
        confidence=confidence,
        model=model_name,
        notes=notes,
    )


def _domain_score(job_spec: JobSpec, demo_text: str) -> float:
    if not job_spec.domain:
        return 3.0
    domain_terms = set(tokenize(job_spec.domain))
    return 5.0 if domain_terms & set(tokenize(demo_text)) else 2.5


def _depth_score(years: float, demo_text: str) -> float:
    score = min(5.0, years / 2.0)  # ~10 years -> full marks
    if _has_any(demo_text, _OWNERSHIP_TOKENS):
        score = min(5.0, score + 1.0)
    return round(score, 2)


def _recency_score(retrieval: AgenticRetrievalResult) -> float:
    for ev in retrieval.evidence.values():
        for retrieved in ev.chunks:
            dates = (retrieved.chunk.dates or "").lower()
            if "present" in dates or "current" in dates:
                return 5.0
    return 3.0


def _build_strengths(findings, retrieval, subscores) -> list[str]:
    out: list[str] = []
    for f in findings:
        if f.status == "met" and f.evidence:
            out.append(f"{f.requirement}: {f.evidence}")
    if subscores["impact"] >= 5.0:
        out.append("Quantified impact evidenced in experience.")
    if retrieval.years_experience >= 5:
        out.append(f"~{retrieval.years_experience} years of derived experience.")
    return out[:6]


def _build_concerns(must_findings, retrieval) -> list[str]:
    out: list[str] = []
    for f in must_findings:
        if f.status == "not_met":
            out.append(f"Hard requirement not met: {f.requirement}")
        elif f.status == "unverified":
            out.append(f"Could not verify from resume: {f.requirement} (confirm in screen)")
    return out
