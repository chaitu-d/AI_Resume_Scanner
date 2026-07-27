# AI-Based Resume Screening — Reference Implementation

A runnable, zero-dependency Python implementation of the agentic RAG resume
screening pipeline described in [README.md](README.md).

It implements the two-pass design:

1. **Longlist pass** — cheap hybrid (BM25 + dense) per-requirement retrieval over
   all resumes to cut the pool down.
2. **Agentic deep-screen pass** — a reflect-and-retry retrieval loop per candidate,
   followed by an evidence-first scoring agent that returns strict JSON.

Around the LLM sits a deterministic layer: hard filters, prompt-injection defense,
protected-attribute stripping, staged bucketing, and a human-review queue.

## Design note: runs offline by default

Real deployments plug in an embedding model + an LLM. So it runs anywhere with just
the standard library, this repo ships:

- a pure-Python BM25 sparse index,
- a hashing-based "dense" vector (a stand-in for a real embedding model), and
- a **heuristic mock LLM** (`HeuristicLLM`) that produces evidence-backed scores
  without any API call.

Swap in a real backend by implementing the `LLMClient` interface in
[resume_screening/llm.py](resume_screening/llm.py) and passing it to the pipeline.

## Run it

```bash
python main.py                      # screen sample data in data/
python main.py --job data/job_description.txt --resumes data/resumes
python main.py --json out.json      # also write full results to JSON
```

## Web app

A zero-dependency web UI (standard-library `http.server`, no Flask needed):

```bash
python web.py                       # then open http://localhost:8000
python web.py --port 9000           # custom port
```

The page lets you paste a job description and any number of resumes (or click
**Load sample data**), pick an advance threshold, and screen. Results render as
Advance / Maybe / Reject buckets with per-requirement evidence (met / unverified /
not-met), a human-review queue, prompt-injection flags, and a fairness audit.

Endpoints: `GET /` (UI), `GET /api/sample` (bundled sample), `POST /api/screen`
(body `{job, resumes:[{id,text}], advance_threshold}` -> JSON report).

## Layout

```
main.py                         CLI entry point
web.py                          zero-dependency web UI + JSON API
resume_screening/
  models.py                     dataclasses (JobSpec, Requirement, ScreeningResult, ...)
  llm.py                        LLMClient interface + HeuristicLLM offline backend
  job_spec.py                   free-text JD -> structured job_spec
  indexing.py                   section chunking + hybrid (BM25 + dense) index
  retrieval.py                  hybrid search, RRF, agentic reflect/retry loop
  fairness.py                   protected-attribute stripping + injection detection
  screening_agent.py            evidence-first per-candidate scorer
  shortlist.py                  staged hard filters + bucketing + review queue
  pipeline.py                   orchestration (ties it all together)
data/
  job_description.txt           sample JD
  resumes/                      sample resumes (incl. one with a prompt injection)
```
