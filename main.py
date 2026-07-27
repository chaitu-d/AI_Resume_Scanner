"""CLI for the resume screening pipeline.

Usage:
    python main.py                                   # screen the bundled sample data
    python main.py --job JD.txt --resumes DIR        # screen your own data
    python main.py --json out.json                   # also dump full results as JSON
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from resume_screening import ScreeningPipeline
from resume_screening.models import Candidate

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_candidates(resumes_dir: str) -> list[Candidate]:
    candidates: list[Candidate] = []
    for name in sorted(os.listdir(resumes_dir)):
        path = os.path.join(resumes_dir, name)
        if not os.path.isfile(path) or not name.lower().endswith((".txt", ".md")):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        candidate_id = os.path.splitext(name)[0]
        candidates.append(Candidate(candidate_id=candidate_id, raw_text=text, source_path=path))
    return candidates


def _print_report(report) -> None:
    spec = report.job_spec
    print("=" * 72)
    print(f"JOB: {spec.role_title}  (seniority: {spec.seniority or 'n/a'})")
    print(f"Domain: {spec.domain or 'n/a'} | Location: {spec.location_or_remote or 'n/a'}")
    print(f"Must-haves: {len(spec.must_haves)} | Nice-to-haves: {len(spec.nice_to_haves)}")
    print("=" * 72)

    if report.removed_by_hard_filter:
        print("\nRemoved by hard filters (logged, not deleted):")
        for cid, reason in report.removed_by_hard_filter:
            print(f"  - {cid}: {reason}")

    print(f"\nLonglist ({len(report.longlist)}): {', '.join(report.longlist)}")

    buckets = report.buckets
    for label, group in (("ADVANCE", buckets.advance), ("MAYBE", buckets.maybe), ("REJECT", buckets.reject)):
        print(f"\n----- {label} ({len(group)}) -----")
        for r in group:
            met = sum(1 for f in r.must_haves if f.status == "met")
            print(
                f"  {r.candidate_id:<18} score={r.overall_score:>3}  "
                f"conf={r.confidence:<6} must-haves {met}/{len(r.must_haves)} met"
            )
            if r.injection_flags:
                print(f"      !! injection flags: {r.injection_flags}")
            for f in r.must_haves:
                mark = {"met": "✓", "not_met": "✗", "unverified": "?"}[f.status]
                ev = f" — {f.evidence}" if f.evidence else ""
                print(f"        [{mark}] {f.requirement}{ev}")

    print("\n----- HUMAN REVIEW QUEUE -----")
    if buckets.review_queue:
        for cid, reason in buckets.review_queue:
            print(f"  - {cid}: {reason}")
    else:
        print("  (empty)")

    print("\n----- FAIRNESS AUDIT -----")
    for k, v in report.fairness_audit.items():
        print(f"  {k}: {v}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agentic RAG resume screening")
    parser.add_argument("--job", default=os.path.join(_HERE, "data", "job_description.txt"))
    parser.add_argument("--resumes", default=os.path.join(_HERE, "data", "resumes"))
    parser.add_argument("--json", dest="json_out", default=None, help="write full results JSON")
    parser.add_argument("--advance-threshold", type=int, default=65)
    args = parser.parse_args(argv)

    if not os.path.isfile(args.job):
        print(f"Job description not found: {args.job}", file=sys.stderr)
        return 2
    if not os.path.isdir(args.resumes):
        print(f"Resumes directory not found: {args.resumes}", file=sys.stderr)
        return 2

    with open(args.job, "r", encoding="utf-8") as fh:
        jd_text = fh.read()
    candidates = load_candidates(args.resumes)
    if not candidates:
        print(f"No resumes (.txt/.md) found in {args.resumes}", file=sys.stderr)
        return 2

    pipeline = ScreeningPipeline(advance_threshold=args.advance_threshold)
    report = pipeline.run(jd_text, candidates)
    _print_report(report)

    if args.json_out:
        payload = {
            "job_spec": {
                "role_title": report.job_spec.role_title,
                "seniority": report.job_spec.seniority,
                "must_haves": [r.req for r in report.job_spec.must_haves],
                "nice_to_haves": [r.req for r in report.job_spec.nice_to_haves],
            },
            "results": [r.to_dict() for r in report.results],
            "review_queue": report.buckets.review_queue,
            "removed_by_hard_filter": report.removed_by_hard_filter,
            "fairness_audit": report.fairness_audit,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nFull results written to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
