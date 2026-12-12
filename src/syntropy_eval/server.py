"""Zero-dependency local browser workbench server for syntropy-eval."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socket import timeout as SocketTimeout
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Any
from urllib.parse import urlparse

from .connectors import (
    DEFAULT_MAX_CHARS,
    auto_fetch_trial_evidence,
    budget_document_text,
    fetch_pmc_document,
    fetch_youtube_transcript,
    ingest_pdf_file,
    parse_subtitle_text,
)
from .evaluator import evaluate_document
from .ingest import ingest_text
from .models import EvaluationReport, ParsedDocument
from .panel import evaluate_panel, make_openai_compatible_reviewer
from .report import ARTIFACT_FILES, verify_report_dir, write_report_bundle
from .rubric import load_rubric

_MAX_RUN_ID_LENGTH = 80
_RUN_ID_RE = re.compile(rf"[A-Za-z0-9_-]{{1,{_MAX_RUN_ID_LENGTH}}}")
_RUN_ALLOCATION_LOCK = Lock()
_SAFE_SLUG_RE = re.compile(r"[^a-z0-9_-]+")
_LOOPBACK_HOST_RE = re.compile(r"(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?", re.IGNORECASE)
_MAX_REQUEST_BYTES = 15 * 1024 * 1024
_BODY_READ_TIMEOUT_SECONDS = 10
_MAX_CONCURRENT_AUDITS = 4
_CONTENT_TYPES = {
    "report.html": "text/html; charset=utf-8",
    "report.md": "text/markdown; charset=utf-8",
    "report.json": "application/json; charset=utf-8",
    "CLAIM-MAP.md": "text/markdown; charset=utf-8",
    "SHA256SUMS": "text/plain; charset=utf-8",
}


def default_rubrics_dir() -> Path:
    """Resolve rubric files in a source checkout or installed package."""
    package_dir = Path(__file__).resolve().parent
    checkout_dir = package_dir.parent.parent
    for candidate in (checkout_dir / "rubrics", package_dir / "rubrics", Path.cwd() / "rubrics"):
        if candidate.is_dir():
            return candidate
    return checkout_dir


def _list_rubrics(rubrics_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not rubrics_dir.is_dir():
        return items
    for path in sorted(rubrics_dir.glob("*.yaml")):
        try:
            pack = load_rubric(path)
            items.append(
                {
                    "id": pack.id,
                    "title": pack.title,
                    "domain": pack.domain,
                    "version": pack.version,
                    "criteria_count": len(pack.criteria),
                    "path": str(path),
                }
            )
        except Exception:
            continue
    return items


def _list_saved_runs(runs_dir: Path, *, limit: int = 25) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for entry in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir() or not _RUN_ID_RE.fullmatch(entry.name):
            continue
        rep_path = entry / "report.json"
        if not rep_path.exists():
            continue
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        runs.append(
            {
                "run_id": entry.name,
                "source_name": rep.get("source_name"),
                "rubric_id": rep.get("rubric_id"),
                "mode": rep.get("mode"),
                "overall_score": rep.get("overall_score"),
                "counts": rep.get("counts"),
                "report_html": f"/runs/{entry.name}/report.html",
                "claim_map": f"/runs/{entry.name}/CLAIM-MAP.md",
            }
        )
        if len(runs) >= limit:
            break
    return runs


def _env_key_status() -> dict[str, bool]:
    """Return boolean readiness of LLM provider keys without exposing any secret values."""
    return {
        "openai_key_set": bool((os.environ.get("OPENAI_API_KEY") or "").strip()),
        "gemini_key_set": bool(
            (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        ),
        "custom_key_set": bool((os.environ.get("SYNTROPY_EVAL_API_KEY") or "").strip()),
    }


def _slugify(value: str) -> str:
    cleaned = _SAFE_SLUG_RE.sub("-", value.lower()).strip("-")
    return (cleaned[:32] or "audit").strip("-")


def _reserve_run_dir(runs_dir: Path, source_name: str, rubric_id: str) -> Path:
    with _RUN_ALLOCATION_LOCK:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_id = f"{stamp}_{_slugify(source_name)}_{_slugify(rubric_id)}"
        attempt = 1
        while True:
            suffix = f"-{attempt}" if attempt > 1 else ""
            run_id = base_id[: _MAX_RUN_ID_LENGTH - len(suffix)] + suffix
            out_dir = runs_dir / run_id
            try:
                out_dir.mkdir(exist_ok=False)
            except FileExistsError:
                attempt += 1
            else:
                return out_dir


def _loopback_authority(value: str) -> tuple[str, int] | None:
    match = _LOOPBACK_HOST_RE.fullmatch(value)
    if match is None:
        return None
    host, port_text = match.groups()
    port = int(port_text) if port_text is not None else 80
    return (host.lower(), port) if port <= 65535 else None


def _ingest_workbench_source(
    source_kind: str,
    source_value: str,
    *,
    filename: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ParsedDocument:
    kind = (source_kind or "").strip().lower()
    raw_val = source_value or ""
    if kind == "pmc":
        if not raw_val.strip():
            raise ValueError("Enter a PubMed Central ID such as PMC7619756.")
        return fetch_pmc_document(raw_val.strip(), max_chars=max_chars)
    if kind == "youtube":
        if not raw_val.strip():
            raise ValueError("Enter a YouTube URL or 11-character video ID.")
        return fetch_youtube_transcript(raw_val.strip(), max_chars=max_chars)
    if kind == "pdf_base64":
        if not raw_val.strip():
            raise ValueError("Select a PDF file before running the audit.")
        raw_bytes = base64.b64decode(raw_val.encode("ascii"), validate=True)
        safe_name = Path(filename or "uploaded.pdf").name or "uploaded.pdf"
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / safe_name
            pdf_path.write_bytes(raw_bytes)
            return ingest_pdf_file(pdf_path, max_chars=max_chars)
    if kind == "text":
        if not raw_val.strip():
            raise ValueError("Paste document text or choose a Markdown/subtitle file.")
        safe_name = Path(filename or "pasted_document.md").name or "pasted_document.md"
        if safe_name.lower().endswith((".vtt", ".srt")):
            doc = parse_subtitle_text(raw_val, source_name=safe_name)
            return ingest_text(
                budget_document_text(doc.raw_text, max_chars=max_chars),
                source_name=safe_name,
            )
        bounded = budget_document_text(raw_val, max_chars=max_chars)
        return ingest_text(bounded, source_name=safe_name)
    raise ValueError(f"Unsupported source_kind {source_kind!r}")


def _render_workbench_html(rubrics_dir: Path) -> str:
    rubrics = _list_rubrics(rubrics_dir)
    options_html = "".join(
        f'<option value="{html.escape(r["id"])}">{html.escape(r["title"])} ({html.escape(r["domain"])})</option>'
        for r in rubrics
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>syntropy-eval — Local Evidence-Grounded Audit Workbench</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-muted: #f1f5f9;
  --text: #0f172a;
  --muted: #475569;
  --border: #94a3b8;
  --accent: #0f766e;
  --accent-text: #ffffff;
  --err: #b91c1c;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1120;
    --surface: #111827;
    --surface-muted: #1e293b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #475569;
    --accent: #14b8a6;
    --accent-text: #042f2e;
    --err: #fca5a5;
  }}
}}
@supports (color: light-dark(white, black)) {{
  :root {{
    --bg: light-dark(#f8fafc, #0b1120);
    --surface: light-dark(#ffffff, #111827);
    --surface-muted: light-dark(#f1f5f9, #1e293b);
    --text: light-dark(#0f172a, #f1f5f9);
    --muted: light-dark(#475569, #94a3b8);
    --border: light-dark(#94a3b8, #475569);
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 1.25rem;
  font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.5;
  background: var(--bg);
  color: var(--text);
  accent-color: var(--accent);
}}
.shell {{
  max-width: 1320px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: minmax(320px, 420px) 1fr;
  gap: 1.25rem;
  align-items: start;
}}
@media (max-width: 900px) {{
  .shell {{ grid-template-columns: 1fr; }}
}}
.panel-box {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.2rem;
}}
h1 {{ margin: 0 0 0.25rem; font-size: 1.3rem; }}
h2 {{ margin: 0 0 0.75rem; font-size: 1.05rem; }}
.hint {{ font-size: 0.85rem; color: var(--muted); margin: 0.25rem 0 0; }}
.field {{
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
  margin-block-end: 1.15rem;
}}
label {{ font-weight: 600; font-size: 0.92rem; }}
fieldset {{
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.7rem 0.85rem;
  margin: 0 0 1.15rem;
}}
legend {{ font-weight: 600; font-size: 0.9rem; padding: 0 0.35rem; }}
.radio-grid {{ display: flex; flex-wrap: wrap; gap: 0.75rem 1.1rem; }}
.radio-opt {{ display: inline-flex; align-items: center; gap: 0.4rem; min-height: 36px; }}
.radio-opt label {{ font-weight: 500; }}
input[type="text"], select, textarea, button {{
  font: inherit;
  font-size: max(1rem, 1em);
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  padding: 0.6rem 0.75rem;
  min-height: 48px;
  width: 100%;
}}
textarea {{ min-height: 120px; resize: vertical; }}
button[type="submit"] {{
  background: var(--accent);
  color: var(--accent-text);
  border-color: var(--accent);
  font-weight: 700;
  cursor: pointer;
}}
button[type="submit"]:disabled {{ opacity: 0.65; cursor: progress; }}
:focus-visible {{ outline: 3px solid var(--accent); outline-offset: 2px; }}
.status-bar {{
  margin-top: 0.85rem;
  padding: 0.65rem 0.8rem;
  border-radius: 8px;
  background: var(--surface-muted);
  font-size: 0.9rem;
}}
.status-bar.error {{ color: var(--err); }}
.history-list {{ list-style: none; padding: 0; margin: 0.75rem 0 0; display: grid; gap: 0.5rem; }}
.history-btn {{
  text-align: left;
  min-height: 44px;
  font-size: 0.88rem;
  background: var(--surface-muted);
  cursor: pointer;
}}
iframe.preview {{
  width: 100%;
  min-height: 78vh;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
}}
.hidden {{ display: none; }}
.receipt-links {{ display: flex; flex-wrap: wrap; gap: 0.75rem; margin-bottom: 0.75rem; font-size: 0.9rem; }}
</style>
</head>
<body>
<div class="shell">
  <section class="panel-box" aria-labelledby="wb-heading">
    <h1 id="wb-heading">syntropy-eval Workbench</h1>
    <p class="hint">Deterministic claim verification, ClinicalTrials.gov cross-checking, and multi-frontier panels.</p>

    <form id="audit-form" action="/api/audit" method="POST" aria-labelledby="wb-heading">
      <fieldset>
        <legend>Source Type</legend>
        <div class="radio-grid">
          <span class="radio-opt"><input type="radio" id="kind-pmc" name="source_kind" value="pmc" checked><label for="kind-pmc">PMC ID</label></span>
          <span class="radio-opt"><input type="radio" id="kind-yt" name="source_kind" value="youtube"><label for="kind-yt">YouTube</label></span>
          <span class="radio-opt"><input type="radio" id="kind-text" name="source_kind" value="text"><label for="kind-text">Paste / MD</label></span>
          <span class="radio-opt"><input type="radio" id="kind-file" name="source_kind" value="file"><label for="kind-file">Local PDF/MD</label></span>
        </div>
      </fieldset>

      <div class="field" id="wrap-single">
        <label for="source-input" id="source-input-label">PubMed Central ID</label>
        <input type="text" id="source-input" name="source_value" placeholder="PMC7619756"
               autocorrect="off" autocapitalize="none" spellcheck="false" aria-describedby="source-help">
        <span id="source-help" class="hint">Fetches open-access XML/BioC full text automatically.</span>
      </div>

      <div class="field hidden" id="wrap-text">
        <label for="source-textarea">Document or Transcript Text</label>
        <textarea id="source-textarea" name="text_value" aria-describedby="text-help"></textarea>
        <span id="text-help" class="hint">Supports Markdown headings or [MM:SS] timestamps.</span>
      </div>

      <div class="field hidden" id="wrap-file">
        <label for="source-file">Upload Local PDF, Markdown, or Subtitle (.vtt/.srt)</label>
        <input type="file" id="source-file" accept=".pdf,.md,.txt,.vtt,.srt">
      </div>

      <div class="field">
        <label for="rubric-select">Evaluation Rubric</label>
        <select id="rubric-select" name="rubric_id">{options_html}</select>
      </div>

      <fieldset>
        <legend>Evaluation Mode</legend>
        <div class="radio-grid">
          <span class="radio-opt"><input type="radio" id="mode-offline" name="mode" value="offline" checked><label for="mode-offline">Offline Structural</label></span>
          <span class="radio-opt"><input type="radio" id="mode-llm" name="mode" value="llm"><label for="mode-llm">Single LLM</label></span>
          <span class="radio-opt"><input type="radio" id="mode-panel" name="mode" value="panel"><label for="mode-panel">GPT + Gemini Panel</label></span>
        </div>
      </fieldset>

      <div class="field">
        <span class="radio-opt">
          <input type="checkbox" id="verify-trials" name="verify_trials" checked>
          <label for="verify-trials">Auto-attach ClinicalTrials.gov v2 records for NCT IDs</label>
        </span>
      </div>

      <button type="submit" id="submit-btn">Run Verified Audit</button>
    </form>

    <div id="status-box" class="status-bar" role="status" aria-live="polite">Ready. Local API keys detected at startup.</div>

    <div style="margin-top: 1.25rem;">
      <h2>Recent Saved Audits</h2>
      <ul id="history-list" class="history-list"></ul>
    </div>
  </section>

  <section class="panel-box" aria-labelledby="preview-heading">
    <h2 id="preview-heading">Verified Audit Report Preview</h2>
    <div id="receipt-links" class="receipt-links hidden"></div>
    <iframe id="report-frame" class="preview" title="Verified syntropy-eval HTML report"></iframe>
  </section>
</div>

<script>
const form = document.getElementById('audit-form');
const statusBox = document.getElementById('status-box');
const submitBtn = document.getElementById('submit-btn');
const wrapSingle = document.getElementById('wrap-single');
const wrapText = document.getElementById('wrap-text');
const wrapFile = document.getElementById('wrap-file');
const sourceInput = document.getElementById('source-input');
const sourceLabel = document.getElementById('source-input-label');
const sourceHelp = document.getElementById('source-help');
const sourceText = document.getElementById('source-textarea');
const sourceFile = document.getElementById('source-file');
const historyList = document.getElementById('history-list');
const reportFrame = document.getElementById('report-frame');
const receiptLinks = document.getElementById('receipt-links');

function updateKindUI() {{
  const kind = form.querySelector('input[name="source_kind"]:checked').value;
  wrapSingle.classList.toggle('hidden', kind !== 'pmc' && kind !== 'youtube');
  wrapText.classList.toggle('hidden', kind !== 'text');
  wrapFile.classList.toggle('hidden', kind !== 'file');
  if (kind === 'pmc') {{
    sourceLabel.textContent = 'PubMed Central ID';
    sourceInput.placeholder = 'PMC7619756';
    sourceHelp.textContent = 'Fetches open-access XML/BioC full text automatically.';
  }} else if (kind === 'youtube') {{
    sourceLabel.textContent = 'YouTube URL or Video ID';
    sourceInput.placeholder = 'https://www.youtube.com/watch?v=...';
    sourceHelp.textContent = 'Extracts timestamped English captions cleanly.';
  }}
}}
for (const radio of form.querySelectorAll('input[name="source_kind"]')) {{
  radio.addEventListener('change', updateKindUI);
}}

let hasSelectedRun = false;

function formatRunStatus(run, prefix) {{
  const counts = run?.counts || {{}};
  const summary = prefix + ' (' + (counts.verified ?? 0) + ' verified, '
    + (counts.quarantined ?? 0) + ' blocked, score ' + (run?.overall_score ?? 'N/A') + '/10).';
  const coverage = criterionCoverage(counts);
  return coverage ? summary + ' ' + coverage : summary;
}}

function showRun(run) {{
  hasSelectedRun = true;
  reportFrame.src = run.report_html;
  receiptLinks.innerHTML = '';
  const items = [
    ['Open report.html', run.report_html],
    ['CLAIM-MAP.md', run.claim_map],
    ['report.json', '/runs/' + encodeURIComponent(run.run_id) + '/report.json']
  ];
  for (const [label, href] of items) {{
    const a = document.createElement('a');
    a.href = href;
    a.target = '_blank';
    a.rel = 'noopener';
    a.textContent = label;
    receiptLinks.appendChild(a);
  }}
  receiptLinks.classList.remove('hidden');
  if (run.counts) {{
    statusBox.classList.remove('error');
    statusBox.textContent = formatRunStatus(run, 'Selected ' + run.run_id);
  }}
}}

function criterionCoverage(counts) {{
  if (counts?.criteria_total == null) return '';
  const coverage = 'Criterion coverage: ' + counts.criteria_covered + '/' + counts.criteria_total
    + ' (' + counts.coverage_weight_pct + '% rubric weight)';
  return counts.criteria_uncovered > 0 ? coverage + ' — incomplete coverage' : coverage;
}}

async function refreshMeta() {{
  const resp = await fetch('/api/meta');
  const meta = await resp.json();
  historyList.innerHTML = '';
  for (const r of meta.runs || []) {{
    const li = document.createElement('li');
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'history-btn';
    btn.textContent = r.run_id + ' · ' + (r.rubric_id || '') + ' (' + (r.overall_score ?? 'N/A') + '/10)';
    const coverage = criterionCoverage(r.counts);
    if (coverage) btn.textContent += ' · ' + coverage;
    btn.addEventListener('click', () => showRun(r));
    li.appendChild(btn);
    historyList.appendChild(li);
  }}
  if (!hasSelectedRun && !submitBtn.disabled) {{
    const keys = [];
    if (meta.keys.openai_key_set) keys.push('OpenAI');
    if (meta.keys.gemini_key_set) keys.push('Gemini');
    if (meta.keys.custom_key_set) keys.push('Custom LLM');
    statusBox.textContent = 'Ready. Configured LLM keys: ' + (keys.length ? keys.join(', ') : 'none (offline mode ready)');
  }}
}}

form.addEventListener('submit', async (event) => {{
  event.preventDefault();
  statusBox.classList.remove('error');
  submitBtn.disabled = true;
  statusBox.textContent = 'Running verification pipeline...';
  try {{
    const kind = form.querySelector('input[name="source_kind"]:checked').value;
    let payloadKind = kind;
    let sourceValue = '';
    let filename = '';

    if (kind === 'pmc' || kind === 'youtube') {{
      sourceValue = sourceInput.value.trim();
    }} else if (kind === 'text') {{
      sourceValue = sourceText.value;
      filename = 'pasted_document.md';
    }} else if (kind === 'file') {{
      const f = sourceFile.files[0];
      if (!f) throw new Error('Select a local file first.');
      filename = f.name;
      if (f.name.toLowerCase().endsWith('.pdf')) {{
        payloadKind = 'pdf_base64';
        const buf = await f.arrayBuffer();
        const bytes = new Uint8Array(buf);
        let bin = '';
        for (let i = 0; i < bytes.length; i += 8192) {{
          bin += String.fromCharCode(...bytes.subarray(i, i + 8192));
        }}
        sourceValue = btoa(bin);
      }} else {{
        payloadKind = 'text';
        sourceValue = await f.text();
      }}
    }}

    const resp = await fetch('/api/audit', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{
        source_kind: payloadKind,
        source_value: sourceValue,
        filename: filename,
        rubric_id: document.getElementById('rubric-select').value,
        mode: form.querySelector('input[name="mode"]:checked').value,
        verify_trials: document.getElementById('verify-trials').checked
      }})
    }});
    const data = await resp.json();
    if (!resp.ok || !data.ok) {{
      throw new Error(data.error || ('Request failed (' + resp.status + ')'));
    }}
    showRun(data);
    await refreshMeta();
    statusBox.textContent = 'Verified (' + data.counts.verified + ' verified, ' + data.counts.quarantined + ' blocked, score ' + (data.overall_score ?? 'N/A') + '/10).';
    statusBox.textContent += ' ' + criterionCoverage(data.counts);
  }} catch (err) {{
    statusBox.classList.add('error');
    statusBox.textContent = err.message || String(err);
  }} finally {{
    submitBtn.disabled = false;
  }}
}});

refreshMeta();
</script>
</body>
</html>
"""


class _WorkbenchHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args: Any,
        rubrics_dir: Path,
        runs_dir: Path,
        audit_slots: BoundedSemaphore,
        **kwargs: Any,
    ) -> None:
        self.rubrics_dir = rubrics_dir
        self.runs_dir = runs_dir
        self.audit_slots = audit_slots
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            (json.dumps(payload, indent=2) + "\n").encode("utf-8"),
        )

    def _send_json_error(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message})

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        hosts = self.headers.get_all("Host", [])
        authority = _loopback_authority(hosts[0]) if len(hosts) == 1 else None
        if authority is None:
            self._send_json_error(HTTPStatus.FORBIDDEN, "Host must be a loopback address.")
            return False
        origins = self.headers.get_all("Origin", [])
        if self.command == "POST" and origins:
            scheme, _, origin_host = origins[0].partition("://")
            if len(origins) != 1 or scheme.lower() != "http" or _loopback_authority(origin_host) != authority:
                self._send_json_error(HTTPStatus.FORBIDDEN, "Origin must match the workbench's loopback address.")
                return False
        return True

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            page = _render_workbench_html(self.rubrics_dir).encode("utf-8")
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", page)
            return

        if path == "/api/meta":
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "rubrics": _list_rubrics(self.rubrics_dir),
                    "keys": _env_key_status(),
                    "runs": _list_saved_runs(self.runs_dir),
                },
            )
            return

        if path.startswith("/runs/"):
            parts = path[len("/runs/") :].split("/")
            if len(parts) != 2:
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})
                return
            run_id, fname = parts
            if not _RUN_ID_RE.fullmatch(run_id) or fname not in ARTIFACT_FILES + ("SHA256SUMS",):
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid artifact path"})
                return
            target = (self.runs_dir / run_id / fname).resolve()
            runs_root = self.runs_dir.resolve()
            if not str(target).startswith(str(runs_root) + os.sep) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Artifact not found"})
                return
            ctype = _CONTENT_TYPES.get(fname, "application/octet-stream")
            self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Unknown route"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/audit":
            self._send_json_error(HTTPStatus.NOT_FOUND, "Unknown route")
            return

        content_types = self.headers.get_all("Content-Type", [])
        if len(content_types) != 1 or content_types[0].partition(";")[0].strip().lower() != "application/json":
            self._send_json_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json.")
            return

        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or re.fullmatch(r"[0-9]+", lengths[0]) is None:
            self._send_json_error(HTTPStatus.BAD_REQUEST, "Content-Length must be a non-negative integer.")
            return
        try:
            length = int(lengths[0])
        except ValueError:
            self._send_json_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.")
            return
        if length <= 0 or length > _MAX_REQUEST_BYTES:
            self._send_json_error(
                HTTPStatus.BAD_REQUEST,
                "Request body missing or exceeds 15 MiB limit.",
            )
            return
        if not self.audit_slots.acquire(blocking=False):
            self._send_json_error(HTTPStatus.TOO_MANY_REQUESTS, "The workbench is busy. Try again shortly.")
            return
        try:
            body = self._read_audit_body(length)
            if body is not None:
                self._run_audit(body)
        finally:
            self.audit_slots.release()

    def _read_audit_body(self, length: int) -> dict[str, Any] | None:
        deadline = monotonic() + _BODY_READ_TIMEOUT_SECONDS
        previous_timeout = self.request.gettimeout()
        raw = bytearray()
        try:
            while len(raw) < length:
                remaining_time = deadline - monotonic()
                if remaining_time <= 0:
                    raise SocketTimeout
                self.request.settimeout(remaining_time)
                chunk = self.rfile.read1(min(length - len(raw), 65536))
                if not chunk:
                    self._send_json_error(HTTPStatus.BAD_REQUEST, "Request body ended before Content-Length.")
                    return None
                raw.extend(chunk)
        except SocketTimeout:
            self._send_json_error(HTTPStatus.REQUEST_TIMEOUT, "Timed out reading the request body.")
            return None
        finally:
            self.request.settimeout(previous_timeout)

        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            self._send_json_error(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
            return None
        if not isinstance(body, dict):
            self._send_json_error(HTTPStatus.BAD_REQUEST, "Request body must be a JSON object.")
            return None
        return body

    def _run_audit(self, body: dict[str, Any]) -> None:
        rubric_id = str(body.get("rubric_id") or "").strip()
        rubrics = {r["id"]: Path(r["path"]) for r in _list_rubrics(self.rubrics_dir)}
        if rubric_id not in rubrics:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": f"Unknown rubric_id {rubric_id!r}."},
            )
            return

        mode = str(body.get("mode") or "offline").strip().lower()
        if mode not in ("offline", "llm", "panel"):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": f"Unsupported mode {mode!r}."},
            )
            return

        keys = _env_key_status()
        if mode == "llm" and not (keys["custom_key_set"] or keys["openai_key_set"] or keys["gemini_key_set"]):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "ok": False,
                    "error": "No LLM API key found in environment (set SYNTROPY_EVAL_API_KEY, OPENAI_API_KEY, or GEMINI_API_KEY) or use 'Offline Structural' mode.",
                },
            )
            return
        if mode == "panel" and not (keys["openai_key_set"] and keys["gemini_key_set"]):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "ok": False,
                    "error": "GPT + Gemini panel mode requires both OPENAI_API_KEY and GEMINI_API_KEY in environment.",
                },
            )
            return

        try:
            doc = _ingest_workbench_source(
                str(body.get("source_kind") or ""),
                str(body.get("source_value") or ""),
                filename=str(body.get("filename") or ""),
                max_chars=int(body.get("max_chars") or DEFAULT_MAX_CHARS),
            )
            rubric = load_rubric(rubrics[rubric_id])
            verify_trials = bool(body.get("verify_trials", False))
            evidence = auto_fetch_trial_evidence(doc) if verify_trials else ()

            report: EvaluationReport
            if mode == "offline":
                report = evaluate_document(doc, rubric, mode="offline", evidence=evidence)
            elif mode == "llm":
                if keys["custom_key_set"]:
                    spec = make_openai_compatible_reviewer(
                        "llm",
                        provider="custom",
                        model=str(body.get("model") or ""),
                        base_url=str(body.get("base_url") or ""),
                    )
                elif keys["openai_key_set"]:
                    spec = make_openai_compatible_reviewer("gpt", provider="openai")
                else:
                    spec = make_openai_compatible_reviewer("gemini", provider="gemini")
                report = evaluate_document(doc, rubric, mode="llm", evidence=evidence, judge=spec.judge)
            else:
                reviewers = [
                    make_openai_compatible_reviewer("gpt", provider="openai"),
                    make_openai_compatible_reviewer("gemini", provider="gemini"),
                ]
                report = evaluate_panel(doc, rubric, reviewers, evidence=evidence)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return

        out_dir = _reserve_run_dir(self.runs_dir, doc.source_name, rubric.id)
        run_id = out_dir.name
        write_report_bundle(report, out_dir)
        ok, errs = verify_report_dir(out_dir)

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": ok,
                "verify_errors": errs,
                "run_id": run_id,
                "source_name": doc.source_name,
                "rubric_id": rubric.id,
                "mode": report.mode,
                "overall_score": report.overall_score,
                "counts": report.counts,
                "panel_counts": report.panel.counts if report.panel else None,
                "report_html": f"/runs/{run_id}/report.html",
                "claim_map": f"/runs/{run_id}/CLAIM-MAP.md",
            },
        )


def create_workbench_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: str | Path = "out/workbench",
    rubrics_dir: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured stdlib ThreadingHTTPServer for the local syntropy-eval workbench."""
    resolved_rubrics = Path(rubrics_dir) if rubrics_dir is not None else default_rubrics_dir()
    resolved_runs = Path(runs_dir)
    resolved_runs.mkdir(parents=True, exist_ok=True)
    handler_cls = partial(
        _WorkbenchHandler,
        rubrics_dir=resolved_rubrics,
        runs_dir=resolved_runs,
        audit_slots=BoundedSemaphore(_MAX_CONCURRENT_AUDITS),
    )
    return ThreadingHTTPServer((host, port), handler_cls)
