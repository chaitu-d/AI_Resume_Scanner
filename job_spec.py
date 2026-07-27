"""Turn a free-text job description into a structured JobSpec (README section 2).

With a real LLM you'd send the extraction prompt below and parse JSON. Offline, a
heuristic parser reads a lightly-structured JD (MUST-HAVE: / NICE-TO-HAVE: lines).
"""

from __future__ import annotations

import re

from .models import JobSpec, Requirement

EXTRACTION_PROMPT = """\
Extract from this job description a structured spec. Separate hard requirements
(disqualifying if absent) from soft preferences. For each requirement, write 2-4
retrieval query variants a resume might phrase it as (synonyms, tools, adjacent titles).

Return JSON:
{
  "role_title": "...",
  "seniority": "junior|mid|senior|lead|...",
  "must_haves": [{"req": "...", "query_variants": ["...","..."]}],
  "nice_to_haves": [{"req": "...", "query_variants": ["..."]}],
  "domain": "...",
  "location_or_remote": "...",
  "dealbreakers": ["e.g. requires on-site X, requires work authorization Y"]
}

Do NOT include any preference, phrasing, or "culture fit" cue that could act as a
proxy for a protected attribute (e.g. "recent grad," "digital native," "native English
speaker" -> rewrite as the actual skill, "clear written communication").
"""

# Hand-built synonym expansion used by the offline extractor to generate query
# variants. A real LLM produces these on the fly.
_SYNONYMS: dict[str, list[str]] = {
    "python": ["python3", "py", "django", "flask", "fastapi"],
    "kubernetes": ["k8s", "container orchestration", "helm", "eks", "gke"],
    "docker": ["containers", "containerization", "dockerfile"],
    "aws": ["amazon web services", "ec2", "s3", "lambda", "cloud"],
    "machine learning": ["ml", "deep learning", "model training", "scikit-learn", "pytorch"],
    "sql": ["postgres", "postgresql", "mysql", "relational database", "queries"],
    "rest": ["rest api", "restful", "http api", "microservices"],
    "leadership": ["led", "managed", "mentored", "team lead", "ownership"],
    "ci/cd": ["continuous integration", "continuous delivery", "github actions", "jenkins", "pipeline"],
    "terraform": ["infrastructure as code", "iac", "cloudformation"],
}

_LABEL_RE = re.compile(r"^\s*(must[- ]?have|nice[- ]?to[- ]?have|dealbreaker)s?\s*:\s*(.+)$", re.I)
_META_RE = re.compile(r"^\s*(role|title|seniority|domain|location|remote)\s*:\s*(.+)$", re.I)


def _query_variants(req: str) -> list[str]:
    variants: list[str] = []
    low = req.lower()
    for key, syns in _SYNONYMS.items():
        if key in low:
            variants.extend(syns)
    # Always include the salient noun phrase itself.
    return list(dict.fromkeys(variants))


def extract_job_spec(jd_text: str, llm=None) -> JobSpec:
    """Extract a JobSpec.

    If `llm` is provided AND returns valid JSON for EXTRACTION_PROMPT, that is used.
    Otherwise falls back to the offline heuristic parser.
    """
    if llm is not None:
        parsed = _try_llm_extraction(jd_text, llm)
        if parsed is not None:
            return parsed
    return _heuristic_extract(jd_text)


def _try_llm_extraction(jd_text: str, llm) -> JobSpec | None:
    import json

    try:
        raw = llm.complete(EXTRACTION_PROMPT, jd_text)
        data = json.loads(raw)
    except Exception:
        return None
    try:
        return JobSpec(
            role_title=data.get("role_title", ""),
            seniority=data.get("seniority", ""),
            must_haves=[
                Requirement(req=r["req"], query_variants=r.get("query_variants", []))
                for r in data.get("must_haves", [])
            ],
            nice_to_haves=[
                Requirement(req=r["req"], query_variants=r.get("query_variants", []))
                for r in data.get("nice_to_haves", [])
            ],
            domain=data.get("domain", ""),
            location_or_remote=data.get("location_or_remote", ""),
            dealbreakers=data.get("dealbreakers", []),
        )
    except (KeyError, TypeError):
        return None


def _heuristic_extract(jd_text: str) -> JobSpec:
    spec = JobSpec(role_title="", seniority="")
    for line in jd_text.splitlines():
        meta = _META_RE.match(line)
        if meta:
            key, value = meta.group(1).lower(), meta.group(2).strip()
            if key in {"role", "title"}:
                spec.role_title = value
            elif key == "seniority":
                spec.seniority = value
            elif key == "domain":
                spec.domain = value
            elif key in {"location", "remote"}:
                spec.location_or_remote = value
            continue

        label = _LABEL_RE.match(line)
        if not label:
            continue
        kind = label.group(1).lower().replace(" ", "").replace("-", "")
        value = label.group(2).strip()
        if kind == "dealbreaker":
            spec.dealbreakers.append(value)
        elif kind == "musthave":
            spec.must_haves.append(Requirement(req=value, query_variants=_query_variants(value)))
        elif kind == "nicetohave":
            spec.nice_to_haves.append(Requirement(req=value, query_variants=_query_variants(value)))

    if not spec.role_title:
        # First non-empty line as a last resort.
        for line in jd_text.splitlines():
            if line.strip():
                spec.role_title = line.strip()
                break
    return spec
