"""Data models shared across the pipeline.

These map directly onto the JSON structures described in README.md sections 1 and 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Requirement:
    """A single job requirement plus the phrasings a resume might use for it."""

    req: str
    query_variants: list[str] = field(default_factory=list)
    weight: float = 1.0

    def all_queries(self) -> list[str]:
        return [self.req, *self.query_variants]


@dataclass
class JobSpec:
    """Structured job specification consumed by the screening agent."""

    role_title: str
    seniority: str
    must_haves: list[Requirement] = field(default_factory=list)
    nice_to_haves: list[Requirement] = field(default_factory=list)
    domain: str = ""
    location_or_remote: str = ""
    dealbreakers: list[str] = field(default_factory=list)


@dataclass
class ResumeChunk:
    """A section-level chunk of a resume with retrieval metadata."""

    candidate_id: str
    section_type: str  # summary | experience | skills | education | projects | other
    text: str
    employer: Optional[str] = None
    dates: Optional[str] = None
    chunk_id: str = ""


@dataclass
class Candidate:
    """A candidate and the raw text of their resume."""

    candidate_id: str
    raw_text: str
    source_path: Optional[str] = None


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, with its fused score."""

    chunk: ResumeChunk
    score: float


@dataclass
class RequirementFinding:
    """Outcome of evaluating one requirement for one candidate."""

    requirement: str
    status: str  # met | not_met | unverified
    evidence: Optional[str] = None


@dataclass
class ScreeningResult:
    """The strict-JSON output of the screening agent (README section 1)."""

    candidate_id: str
    overall_score: int
    recommendation: str  # advance | maybe | reject
    must_haves: list[RequirementFinding] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    unverified_gaps: list[str] = field(default_factory=list)
    injection_flags: list[str] = field(default_factory=list)
    confidence: str = "medium"  # high | medium | low
    # Provenance / audit trail (README section 6).
    model: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id,
            "overall_score": self.overall_score,
            "recommendation": self.recommendation,
            "must_haves": [
                {
                    "requirement": f.requirement,
                    "status": f.status,
                    "evidence": f.evidence,
                }
                for f in self.must_haves
            ],
            "strengths": self.strengths,
            "concerns": self.concerns,
            "unverified_gaps": self.unverified_gaps,
            "injection_flags": self.injection_flags,
            "confidence": self.confidence,
            "model": self.model,
            "notes": self.notes,
        }
