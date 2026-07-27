"""End-to-end orchestration (README section 7).

Ties together: job-spec extraction -> hybrid index -> hard filters -> longlist ->
agentic deep-screen -> cross-calibration -> bucket/route -> fairness audit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .fairness import detect_injection, sanitize_resume
from .indexing import build_hybrid_index
from .job_spec import extract_job_spec
from .llm import HeuristicLLM, LLMClient
from .models import Candidate, JobSpec, ScreeningResult
from .retrieval import agentic_retrieve
from .screening_agent import screen_candidate
from .shortlist import (
    BucketedResults,
    build_longlist,
    bucket_and_route,
    fails_hard_filters,
)


@dataclass
class PipelineReport:
    job_spec: JobSpec
    results: list[ScreeningResult] = field(default_factory=list)
    buckets: BucketedResults | None = None
    longlist: list[str] = field(default_factory=list)
    removed_by_hard_filter: list[tuple[str, str]] = field(default_factory=list)
    fairness_audit: dict = field(default_factory=dict)


class ScreeningPipeline:
    def __init__(
        self,
        llm: LLMClient | None = None,
        longlist_size: int = 25,
        borderline_size: int = 10,
        advance_threshold: int = 65,
    ):
        self.llm = llm or HeuristicLLM()
        self.longlist_size = longlist_size
        self.borderline_size = borderline_size
        self.advance_threshold = advance_threshold

    def run(self, jd_text: str, candidates: list[Candidate]) -> PipelineReport:
        # --- Fairness pre-processing: strip protected attributes on intake. ---
        redacted_map: dict[str, list[str]] = {}
        injection_map: dict[str, list[str]] = {}
        sanitized: list[Candidate] = []
        for c in candidates:
            # Detect injection on the ORIGINAL text (attacks may hide in any field).
            injection_map[c.candidate_id] = detect_injection(c.raw_text)
            clean_text, redacted = sanitize_resume(c.raw_text)
            redacted_map[c.candidate_id] = redacted
            sanitized.append(
                Candidate(
                    candidate_id=c.candidate_id,
                    raw_text=clean_text,
                    source_path=c.source_path,
                )
            )

        job_spec = extract_job_spec(jd_text, llm=self.llm)
        index = build_hybrid_index(sanitized)

        report = PipelineReport(job_spec=job_spec)

        # --- Stage 1: deterministic hard filters. ---
        survivors: list[Candidate] = []
        for c in sanitized:
            reason = fails_hard_filters(c, job_spec)
            if reason:
                report.removed_by_hard_filter.append((c.candidate_id, reason))
            else:
                survivors.append(c)

        # --- Stage 2: cheap longlist. ---
        longlist_ids = set(
            build_longlist(
                survivors,
                job_spec,
                index,
                top_k=self.longlist_size,
                borderline=self.borderline_size,
            )
        )
        report.longlist = [c.candidate_id for c in survivors if c.candidate_id in longlist_ids]

        # --- Stage 3: agentic deep-screen on the longlist. ---
        results: list[ScreeningResult] = []
        for c in survivors:
            if c.candidate_id not in longlist_ids:
                continue
            retrieval = agentic_retrieve(c.candidate_id, job_spec, index)
            scored = screen_candidate(
                job_spec,
                retrieval,
                injection_flags=injection_map.get(c.candidate_id, []),
                redacted_attributes=redacted_map.get(c.candidate_id, []),
                model_name=self.llm.name,
                advance_threshold=self.advance_threshold,
            )
            results.append(scored)

        # --- Cross-candidate calibration (README section 5). ---
        results = self._cross_calibrate(results)
        report.results = results

        # --- Stages 4-5: bucket and route. ---
        report.buckets = bucket_and_route(results)

        # --- Fairness audit (README section 6). ---
        report.fairness_audit = self._fairness_audit(report, redacted_map)
        return report

    @staticmethod
    def _cross_calibrate(results: list[ScreeningResult]) -> list[ScreeningResult]:
        """Light relative calibration: flag score compression on the shortlist.

        A real system would re-rank comparatively; here we annotate percentile so
        recruiters see relative standing, keeping absolute scores intact.
        """
        if not results:
            return results
        ordered = sorted(results, key=lambda r: r.overall_score)
        n = len(ordered)
        for i, r in enumerate(ordered):
            pct = round(100 * (i + 1) / n)
            r.notes.append(f"relative_percentile≈{pct}")
        return results

    @staticmethod
    def _fairness_audit(report: PipelineReport, redacted_map: dict) -> dict:
        total = len(report.results)
        redacted_any = sum(1 for v in redacted_map.values() if v)
        injected = sum(1 for r in report.results if r.injection_flags)
        return {
            "candidates_screened": total,
            "candidates_with_redacted_attributes": redacted_any,
            "candidates_with_injection_flags": injected,
            "note": (
                "Protected attributes were stripped pre-scoring. Auto-reject is disabled; "
                "all 'maybe', high-score 'reject', and injection cases route to a human. "
                "Verify jurisdiction-specific bias-audit obligations before deployment."
            ),
        }
