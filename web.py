"""Zero-dependency web app for the resume screening pipeline.

Runs a standard-library HTTP server (no Flask/Django needed):

    python web.py                 # then open http://localhost:8000

Endpoints:
    GET  /                -> single-page UI
    GET  /api/sample      -> bundled sample job + resumes (to prefill the form)
    POST /api/screen      -> run the pipeline; body: {job, resumes:[{id,text}], advance_threshold}
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from resume_screening import ScreeningPipeline
from resume_screening.models import Candidate

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "data")


def _load_sample() -> dict:
    job_path = os.path.join(_DATA, "job_description.txt")
    resumes_dir = os.path.join(_DATA, "resumes")
    job = ""
    if os.path.isfile(job_path):
        with open(job_path, "r", encoding="utf-8") as fh:
            job = fh.read()
    resumes = []
    if os.path.isdir(resumes_dir):
        for name in sorted(os.listdir(resumes_dir)):
            path = os.path.join(resumes_dir, name)
            if os.path.isfile(path) and name.lower().endswith((".txt", ".md")):
                with open(path, "r", encoding="utf-8") as fh:
                    resumes.append({"id": os.path.splitext(name)[0], "text": fh.read()})
    return {"job": job, "resumes": resumes}


def _run_pipeline(job: str, resumes: list[dict], advance_threshold: int) -> dict:
    candidates = [
        Candidate(candidate_id=(r.get("id") or f"candidate_{i}"), raw_text=r.get("text", ""))
        for i, r in enumerate(resumes)
        if r.get("text", "").strip()
    ]
    pipeline = ScreeningPipeline(advance_threshold=advance_threshold)
    report = pipeline.run(job, candidates)
    return {
        "job_spec": {
            "role_title": report.job_spec.role_title,
            "seniority": report.job_spec.seniority,
            "domain": report.job_spec.domain,
            "location_or_remote": report.job_spec.location_or_remote,
            "must_haves": [r.req for r in report.job_spec.must_haves],
            "nice_to_haves": [r.req for r in report.job_spec.nice_to_haves],
            "dealbreakers": report.job_spec.dealbreakers,
        },
        "longlist": report.longlist,
        "removed_by_hard_filter": report.removed_by_hard_filter,
        "buckets": {
            "advance": [r.to_dict() for r in report.buckets.advance],
            "maybe": [r.to_dict() for r in report.buckets.maybe],
            "reject": [r.to_dict() for r in report.buckets.reject],
        },
        "review_queue": report.buckets.review_queue,
        "fairness_audit": report.fairness_audit,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "ResumeScreen/1.0"

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: dict) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args) -> None:  # quieter logging
        pass

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/api/sample":
            self._send_json(200, _load_sample())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/screen":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid JSON body"})
            return

        job = data.get("job", "")
        resumes = data.get("resumes", [])
        threshold = int(data.get("advance_threshold", 65))
        if not job.strip():
            self._send_json(400, {"error": "job description is required"})
            return
        if not resumes:
            self._send_json(400, {"error": "at least one resume is required"})
            return
        try:
            result = _run_pipeline(job, resumes, threshold)
        except Exception as exc:  # keep the server alive on bad input
            self._send_json(500, {"error": f"pipeline error: {exc}"})
            return
        self._send_json(200, result)


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>AI Resume Screening</title>
<style>
  :root {
    --bg:#0f172a; --panel:#1e293b; --panel2:#273449; --text:#e2e8f0; --muted:#94a3b8;
    --advance:#22c55e; --maybe:#eab308; --reject:#ef4444; --accent:#38bdf8; --border:#334155;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    background:var(--bg); color:var(--text); }
  header { padding:20px 28px; border-bottom:1px solid var(--border); }
  header h1 { margin:0; font-size:20px; }
  header p { margin:4px 0 0; color:var(--muted); font-size:13px; }
  .wrap { display:grid; grid-template-columns:minmax(320px,420px) 1fr; gap:0; min-height:calc(100vh - 74px); }
  .left { padding:20px 24px; border-right:1px solid var(--border); overflow:auto; }
  .right { padding:20px 24px; overflow:auto; }
  label { display:block; font-size:12px; text-transform:uppercase; letter-spacing:.05em;
    color:var(--muted); margin:14px 0 6px; }
  textarea, input, select { width:100%; background:var(--panel); color:var(--text);
    border:1px solid var(--border); border-radius:8px; padding:10px; font-size:13px; font-family:inherit; }
  textarea { resize:vertical; }
  .resume { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px; margin-bottom:10px; }
  .resume input { margin-bottom:6px; }
  .row { display:flex; gap:8px; align-items:center; }
  button { background:var(--accent); color:#02121f; border:none; border-radius:8px;
    padding:10px 16px; font-weight:600; cursor:pointer; font-size:14px; }
  button.secondary { background:var(--panel2); color:var(--text); border:1px solid var(--border); }
  button.small { padding:6px 10px; font-size:12px; }
  .actions { display:flex; gap:10px; margin-top:16px; flex-wrap:wrap; }
  .bucket { margin-bottom:22px; }
  .bucket h2 { font-size:14px; text-transform:uppercase; letter-spacing:.06em; margin:0 0 10px;
    display:flex; align-items:center; gap:8px; }
  .pill { font-size:11px; padding:2px 8px; border-radius:999px; background:var(--panel2); color:var(--muted); }
  .card { background:var(--panel); border:1px solid var(--border); border-left-width:4px;
    border-radius:8px; padding:12px 14px; margin-bottom:10px; }
  .card.advance { border-left-color:var(--advance); }
  .card.maybe { border-left-color:var(--maybe); }
  .card.reject { border-left-color:var(--reject); }
  .card .head { display:flex; justify-content:space-between; align-items:baseline; gap:10px; }
  .card .name { font-weight:600; }
  .score { font-size:22px; font-weight:700; }
  .meta { color:var(--muted); font-size:12px; margin:4px 0 8px; }
  .req { font-size:12px; margin:3px 0; }
  .req .mk { display:inline-block; width:16px; }
  .met { color:var(--advance); } .unv { color:var(--maybe); } .no { color:var(--reject); }
  .ev { color:var(--muted); }
  .flags { color:var(--reject); font-size:12px; margin-top:6px; }
  .tags span { display:inline-block; background:var(--panel2); color:var(--muted);
    font-size:11px; padding:2px 8px; border-radius:6px; margin:2px 4px 2px 0; }
  .audit { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; font-size:13px; }
  .audit .note { color:var(--muted); margin-top:8px; }
  .empty { color:var(--muted); font-style:italic; font-size:13px; }
  .spec { background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px 14px; margin-bottom:18px; font-size:13px; }
  details summary { cursor:pointer; color:var(--accent); font-size:12px; }
  .err { color:var(--reject); font-size:13px; margin-top:10px; }
</style>
</head>
<body>
<header>
  <h1>AI-Based Resume Screening &amp; Shortlisting</h1>
  <p>Agentic RAG pipeline &middot; evidence-first scoring &middot; bias &amp; prompt-injection controls &middot; human-in-the-loop</p>
</header>
<div class="wrap">
  <div class="left">
    <label for="job">Job Description</label>
    <textarea id="job" rows="10" placeholder="Paste the job description (supports MUST-HAVE:/NICE-TO-HAVE:/DEALBREAKER: lines)"></textarea>

    <label>Advance threshold: <span id="thVal">65</span></label>
    <input type="range" id="threshold" min="0" max="100" value="65" />

    <label>Resumes <span class="pill" id="rcount">0</span></label>
    <div id="resumes"></div>
    <button class="secondary small" id="addResume" type="button">+ Add resume</button>

    <div class="actions">
      <button id="run" type="button">Screen candidates</button>
      <button class="secondary" id="loadSample" type="button">Load sample data</button>
    </div>
    <div class="err" id="error"></div>
  </div>

  <div class="right" id="results">
    <p class="empty">Load the sample data or paste your own, then click &ldquo;Screen candidates&rdquo;.</p>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
let resumeSeq = 0;

function addResume(id="", text="") {
  resumeSeq++;
  const div = document.createElement("div");
  div.className = "resume";
  div.innerHTML = `
    <div class="row">
      <input class="rid" placeholder="candidate id" value="${escapeHtml(id)}" />
      <button class="secondary small rm" type="button">Remove</button>
    </div>
    <textarea class="rtext" rows="5" placeholder="Paste resume text">${escapeHtml(text)}</textarea>`;
  div.querySelector(".rm").onclick = () => { div.remove(); updateCount(); };
  $("resumes").appendChild(div);
  updateCount();
}

function updateCount() { $("rcount").textContent = document.querySelectorAll(".resume").length; }

function escapeHtml(s){ return (s||"").replace(/[&<>"']/g, c => (
  {"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c])); }

async function loadSample() {
  const r = await fetch("/api/sample");
  const data = await r.json();
  $("job").value = data.job || "";
  $("resumes").innerHTML = "";
  (data.resumes || []).forEach(x => addResume(x.id, x.text));
}

function collectResumes() {
  return Array.from(document.querySelectorAll(".resume")).map((d,i) => ({
    id: d.querySelector(".rid").value.trim() || ("candidate_"+i),
    text: d.querySelector(".rtext").value
  })).filter(r => r.text.trim());
}

async function run() {
  $("error").textContent = "";
  const body = {
    job: $("job").value,
    resumes: collectResumes(),
    advance_threshold: parseInt($("threshold").value, 10)
  };
  if (!body.job.trim()) { $("error").textContent = "Job description is required."; return; }
  if (!body.resumes.length) { $("error").textContent = "Add at least one resume."; return; }
  $("results").innerHTML = '<p class="empty">Screening…</p>';
  try {
    const resp = await fetch("/api/screen", {
      method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)
    });
    const data = await resp.json();
    if (!resp.ok) { $("error").textContent = data.error || "Error"; $("results").innerHTML=""; return; }
    render(data);
  } catch (e) {
    $("error").textContent = "Request failed: " + e;
    $("results").innerHTML = "";
  }
}

function reqLine(f) {
  const cls = f.status === "met" ? "met" : (f.status === "not_met" ? "no" : "unv");
  const mk = f.status === "met" ? "✓" : (f.status === "not_met" ? "✗" : "?");
  const ev = f.evidence ? ` <span class="ev">— ${escapeHtml(f.evidence)}</span>` : "";
  return `<div class="req ${cls}"><span class="mk">${mk}</span>${escapeHtml(f.requirement)}${ev}</div>`;
}

function card(r, kind) {
  const met = r.must_haves.filter(f=>f.status==="met").length;
  const flags = r.injection_flags.length
    ? `<div class="flags">⚠ prompt-injection flagged: ${r.injection_flags.map(escapeHtml).join("; ")}</div>` : "";
  const strengths = (r.strengths||[]).slice(0,3).map(s=>`<span>${escapeHtml(s)}</span>`).join("");
  const concerns = (r.concerns||[]).map(escapeHtml).join("<br>");
  return `<div class="card ${kind}">
    <div class="head"><span class="name">${escapeHtml(r.candidate_id)}</span>
      <span class="score">${r.overall_score}</span></div>
    <div class="meta">confidence: ${r.confidence} &middot; must-haves ${met}/${r.must_haves.length} met &middot; model: ${escapeHtml(r.model)}</div>
    ${r.must_haves.map(reqLine).join("")}
    ${concerns ? `<div class="req no" style="margin-top:6px">${concerns}</div>` : ""}
    ${flags}
    ${strengths ? `<details><summary>strengths &amp; evidence</summary><div class="tags" style="margin-top:6px">${strengths}</div></details>` : ""}
  </div>`;
}

function bucketBlock(title, items, kind) {
  const body = items.length
    ? items.map(r=>card(r,kind)).join("")
    : `<p class="empty">None.</p>`;
  return `<div class="bucket"><h2>${title} <span class="pill">${items.length}</span></h2>${body}</div>`;
}

function render(d) {
  const s = d.job_spec;
  const spec = `<div class="spec"><strong>${escapeHtml(s.role_title||"Role")}</strong>
    &middot; ${escapeHtml(s.seniority||"n/a")} &middot; ${escapeHtml(s.domain||"")} &middot; ${escapeHtml(s.location_or_remote||"")}
    <br><span class="ev">Must-haves: ${s.must_haves.length} &middot; Nice-to-haves: ${s.nice_to_haves.length}
    &middot; Longlist: ${d.longlist.length}</span></div>`;

  const removed = d.removed_by_hard_filter.length
    ? `<div class="bucket"><h2>Removed by hard filter <span class="pill">${d.removed_by_hard_filter.length}</span></h2>`
      + d.removed_by_hard_filter.map(x=>`<div class="req no">${escapeHtml(x[0])}: ${escapeHtml(x[1])}</div>`).join("") + `</div>`
    : "";

  const queue = d.review_queue.length
    ? d.review_queue.map(x=>`<div class="req"><span class="mk unv">→</span>${escapeHtml(x[0])}: <span class="ev">${escapeHtml(x[1])}</span></div>`).join("")
    : `<p class="empty">Empty.</p>`;

  const a = d.fairness_audit;
  const audit = `<div class="audit">
    <div><strong>Fairness audit</strong></div>
    <div>Candidates screened: ${a.candidates_screened}</div>
    <div>With redacted protected attributes: ${a.candidates_with_redacted_attributes}</div>
    <div>With injection flags: ${a.candidates_with_injection_flags}</div>
    <div class="note">${escapeHtml(a.note)}</div>
  </div>`;

  $("results").innerHTML = spec + removed
    + bucketBlock("Advance", d.buckets.advance, "advance")
    + bucketBlock("Maybe", d.buckets.maybe, "maybe")
    + bucketBlock("Reject", d.buckets.reject, "reject")
    + `<div class="bucket"><h2>Human review queue <span class="pill">${d.review_queue.length}</span></h2>${queue}</div>`
    + audit;
}

$("addResume").onclick = () => addResume();
$("loadSample").onclick = loadSample;
$("run").onclick = run;
$("threshold").oninput = (e) => $("thVal").textContent = e.target.value;

loadSample();
</script>
</body>
</html>
"""


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Resume screening web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Resume screening web app running at {url}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
