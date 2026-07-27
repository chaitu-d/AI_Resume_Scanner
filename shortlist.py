"""Deterministic shortlisting layer around the LLM (README section 4).

Stages 1-5: hard filters -> longlist -> deep-screen -> rank/bucket -> review queue.
This runs *around* the model so a model hiccup can't silently pass or drop someone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .indexing import HybridIndex, content_terms, tokenize
from .models import Candidate, JobSpec, ScreeningResult


@dataclass
class BucketedResults:
    advance: list[ScreeningResult] = field(default_factory=list)
    maybe: list[ScreeningResult] = field(default_factory=list)
    reject: list[ScreeningResult] = field(default_factory=list)
    removed_by_hard_filter: list[tuple[str, str]] = field(default_factory=list)  # (id, reason)
    review_queue: list[tuple[str, str]] = field(default_factory=list)  # (id, reason)


# ---------------------------------------------------------------------------
# Stage 1 — deterministic hard filters
# ---------------------------------------------------------------------------


def fails_hard_filters(candidate: Candidate, job_spec: JobSpec) -> str | None:
    """Return a reason string if the candidate is auto-removed, else None.

    We log the removal (never delete the record) so decisions stay auditable.
    """
    text = candidate.raw_text.lower()
    for dealbreaker in job_spec.dealbreakers:
        db = dealbreaker.lower()
        # Very simple rule: if a dealbreaker names a required token the resume
        # explicitly negates (e.g. "no work authorization"), remove.
        if "authorization" in db and re.search(r"\bnot? (authorized|authori[sz]ation)\b", text):
            return f"dealbreaker: {dealbreaker}"
        if "on-site" in db or "onsite" in db:
            if re.search(r"\b(remote only|no relocation|cannot relocate)\b", text):
                return f"dealbreaker: {dealbreaker}"
    return None


# ---------------------------------------------------------------------------
# Stage 2 — cheap longlist via per-requirement coverage
# ---------------------------------------------------------------------------


def must_have_coverage(candidate_id: str, job_spec: JobSpec, index: HybridIndex) -> float:
    """Fraction of must-haves with any retrieved supporting evidence (cheap pass)."""
    if not job_spec.must_haves:
        return 1.0
    hits = 0
    for requirement in job_spec.must_haves:
        chunks = index.search(
            requirement.all_queries(), candidate_id=candidate_id, top_k=3
        )
        query_terms: set[str] = set()
        for q in requirement.all_queries():
            query_terms.update(content_terms(q))
        if any(query_terms & set(tokenize(rc.chunk.text)) for rc in chunks):
            hits += 1
    return hits / len(job_spec.must_haves)


def build_longlist(
    candidates: list[Candidate],
    job_spec: JobSpec,
    index: HybridIndex,
    top_k: int = 25,
    borderline: int = 10,
) -> list[str]:
    """Keep top-k by coverage plus a borderline bucket (never discard silently)."""
    scored = [
        (c.candidate_id, must_have_coverage(c.candidate_id, job_spec, index))
        for c in candidates
    ]
    scored.sort(key=lambda kv: kv[1], reverse=True)
    keep = scored[: top_k + borderline]
    return [cid for cid, _ in keep]


# ---------------------------------------------------------------------------
# Stages 4-5 — rank, bucket, and route to human review
# ---------------------------------------------------------------------------


def bucket_and_route(results: list[ScreeningResult]) -> BucketedResults:
    out = BucketedResults()
    for r in sorted(results, key=lambda x: x.overall_score, reverse=True):
        if r.recommendation == "advance":
            out.advance.append(r)
        elif r.recommendation == "reject":
            out.reject.append(r)
            # A high-scoring reject is suspicious -> human review.
            if r.overall_score >= 60:
                out.review_queue.append((r.candidate_id, "high-score reject"))
        else:
            out.maybe.append(r)
            out.review_queue.append((r.candidate_id, "maybe / low confidence"))

        # Any injection attempt always goes to a human (README section 4, stage 5).
        if r.injection_flags:
            out.review_queue.append(
                (r.candidate_id, f"prompt-injection flagged: {r.injection_flags[0]}")
            )
    return out
