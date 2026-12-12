"""Evaluation orchestration with pluggable offline/LLM judges behind the grounding gate."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol, TypedDict

from .grounding import verify_claim
from .models import (
    ClaimAudit,
    CriterionScore,
    EvaluationReport,
    ParsedDocument,
    PrimaryEvidence,
    RawClaimFinding,
    RubricCriterion,
    RubricPack,
)

VERSION = "0.6.1"


class JudgeBackend(Protocol):
    """Protocol for pluggable judge backends producing unverified RawClaimFindings."""

    def propose_findings(
        self,
        document: ParsedDocument,
        rubric: RubricPack,
        evidence: tuple[PrimaryEvidence, ...],
    ) -> list[RawClaimFinding]:
        ...


def _parse_llm_json(content: str) -> list[dict[str, Any]]:
    """Strip reasoning tags/markdown fences and extract findings list from LLM JSON."""
    text = (content or "").strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return [x for x in parsed if isinstance(x, dict)]
    if isinstance(parsed, dict):
        items = parsed.get("findings") or []
        if isinstance(items, list):
            return [x for x in items if isinstance(x, dict)]
    return []


def _dedupe_claim_ids(findings: list[RawClaimFinding]) -> list[RawClaimFinding]:
    """Ensure unique claim IDs across per-criterion judge calls while keeping distinct labels."""
    used: set[str] = set()
    counter = 1
    out: list[RawClaimFinding] = []
    for f in findings:
        cid = f.claim_id.strip()
        if not cid or cid in used:
            while f"C{counter:02d}" in used:
                counter += 1
            cid = f"C{counter:02d}"
            counter += 1
            used.add(cid)
            out.append(replace(f, claim_id=cid))
        else:
            used.add(cid)
            out.append(f)
    return out


def _build_system_prompt(criteria: tuple[RubricCriterion, ...]) -> str:
    target_ids = ", ".join(c.id for c in criteria)
    schema_example = {
        "findings": [
            {
                "criterion_id": criteria[0].id,
                "claim_id": "C01",
                "claim_text": "Concise claim audited against the rubric criterion.",
                "source_quote": "Exact verbatim substring (>= 20 chars) copied strictly from document_text.",
                "proposed_verdict": "supported",
                "rationale": "Neutral justification citing ONLY numbers present in document_text or cited primary_evidence.",
                "score": 8.0,
                "evidence_ids": [],
                "evidence_quote": "",
                "missing_evidence_fields": [],
            }
        ]
    }
    return (
        f"You are a strict evidence-grounded audit engine. Audit the target criterion IDs ({target_ids}) "
        "and return 1 to 2 concrete findings per target criterion (never return an empty 'findings' list "
        "when document_text contains relevant claims, methods, or omissions). "
        "Return ONLY a JSON object with a top-level 'findings' list matching this schema:\n"
        f"{json.dumps(schema_example)}\n"
        "Rules: "
        "(1) Copy 'source_quote' VERBATIM (>= 20 chars exact substring) ONLY from document_text — "
        "NEVER copy text from primary_evidence into 'source_quote'. "
        "(2) 'proposed_verdict' MUST be one of: supported, partially_supported, contradicted, mu_unresolved. "
        "(3) If required evidence, controls, statistical power, or budget costings are absent or contested, "
        "set 'proposed_verdict' to 'mu_unresolved' and list missing items in 'missing_evidence_fields'. "
        "(4) When 'requires_primary_evidence' is true, both non-empty 'evidence_ids' and a non-blank "
        "'evidence_quote' copied VERBATIM from a cited primary_evidence item's 'excerpt' are required. "
        "Whenever 'evidence_ids' is non-empty, copy the quote from a cited excerpt. If there is no "
        "citable evidence, leave 'evidence_ids' empty and set 'evidence_quote' to \"\". "
        "(5) NEVER invent numbers, p-values, percentages, or currency figures in 'claim_text' or 'rationale' "
        "that do not appear in document_text or cited primary_evidence."
    )


def _build_user_prompt(
    document: ParsedDocument,
    rubric: RubricPack,
    criteria: tuple[RubricCriterion, ...],
    evidence: tuple[PrimaryEvidence, ...],
) -> str:
    criteria_block = [
        {
            "id": c.id,
            "title": c.title,
            "check_type": c.check_type,
            "requires_primary_evidence": c.requires_primary_evidence,
            "description": c.description,
            "guidance": list(c.guidance),
        }
        for c in criteria
    ]
    evidence_block = [
        {
            "id": ev.id,
            "title": ev.title,
            "source": ev.source,
            "published_at": ev.published_at,
            "excerpt": ev.excerpt,
        }
        for ev in evidence
    ]
    return json.dumps(
        {
            "rubric": {"id": rubric.id, "title": rubric.title, "criteria": criteria_block},
            "primary_evidence": evidence_block,
            "document_text": document.raw_text,
        }
    )


def _propose_by_criterion(
    criteria: tuple[RubricCriterion, ...],
    propose: Callable[[tuple[RubricCriterion, ...]], list[RawClaimFinding]],
    *,
    per_criterion: bool,
    criterion_workers: int,
) -> list[RawClaimFinding]:
    if not criteria:
        return []
    if not per_criterion or len(criteria) == 1:
        return _dedupe_claim_ids(propose(criteria))

    groups = [(criterion,) for criterion in criteria]
    workers = max(1, min(criterion_workers, len(groups)))
    if workers == 1:
        return _dedupe_claim_ids([finding for group in groups for finding in propose(group)])
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return _dedupe_claim_ids(
            [finding for findings in pool.map(propose, groups) for finding in findings]
        )


class OpenAICompatibleJudge:
    """Zero-dependency HTTP adapter for OpenAI-compatible chat/completions endpoints."""

    RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int | None = None,
        per_criterion: bool | None = None,
        criterion_workers: int | None = None,
        max_retries: int = 2,
    ) -> None:
        self.api_key = api_key or os.environ.get("SYNTROPY_EVAL_API_KEY", "")
        self.model = model or os.environ.get("SYNTROPY_EVAL_MODEL", "gpt-4.1-mini")
        self.base_url = (
            base_url or os.environ.get("SYNTROPY_EVAL_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else int(os.environ.get("SYNTROPY_EVAL_TIMEOUT", "180"))
        )
        self.per_criterion = (
            per_criterion
            if per_criterion is not None
            else os.environ.get("SYNTROPY_EVAL_PER_CRITERION", "1") != "0"
        )
        env_workers = os.environ.get("SYNTROPY_EVAL_CRITERION_WORKERS", "").strip()
        self.criterion_workers = (
            criterion_workers
            if criterion_workers is not None
            else (int(env_workers) if env_workers else 4)
        )
        self.max_retries = max(0, int(max_retries))
        self._usage_lock = threading.Lock()
        self.last_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def _propose_for_criteria(
        self,
        document: ParsedDocument,
        rubric: RubricPack,
        criteria: tuple[RubricCriterion, ...],
        evidence: tuple[PrimaryEvidence, ...],
    ) -> list[RawClaimFinding]:
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": _build_system_prompt(criteria)},
                    {"role": "user", "content": _build_user_prompt(document, rubric, criteria, evidence)},
                ],
            }
        ).encode("utf-8")

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                usage = payload.get("usage")
                if isinstance(usage, dict):
                    with self._usage_lock:
                        self.last_usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                        self.last_usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                        self.last_usage["total_tokens"] += int(usage.get("total_tokens") or 0)
                content = payload["choices"][0]["message"]["content"]
                return findings_from_dicts(_parse_llm_json(content))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in self.RETRYABLE_HTTP_CODES or attempt >= self.max_retries:
                    raise
                exc.close()
            except (urllib.error.URLError, TimeoutError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
            time.sleep(1.0 * (2**attempt))

        assert last_exc is not None
        raise last_exc

    def propose_findings(
        self,
        document: ParsedDocument,
        rubric: RubricPack,
        evidence: tuple[PrimaryEvidence, ...],
    ) -> list[RawClaimFinding]:
        if not self.api_key:
            raise RuntimeError(
                "SYNTROPY_EVAL_API_KEY is not set. Use --mode offline or export SYNTROPY_EVAL_API_KEY."
            )
        with self._usage_lock:
            self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return _propose_by_criterion(
            rubric.criteria,
            lambda criteria: self._propose_for_criteria(document, rubric, criteria, evidence),
            per_criterion=self.per_criterion,
            criterion_workers=self.criterion_workers,
        )


class _CLIUsage(TypedDict):
    calls: int
    prompt_chars: int
    output_chars: int
    duration_s: float
    backend: str


class SubprocessCLIBackend:
    """Run a judge command with a UTF-8 prompt on stdin and read its JSON findings."""

    _EMPTY_USAGE: _CLIUsage = {
        "calls": 0,
        "prompt_chars": 0,
        "output_chars": 0,
        "duration_s": 0.0,
        "backend": "cli",
    }

    def __init__(
        self,
        *,
        command: Sequence[str] | str,
        model: str | None = None,
        timeout_seconds: int = 240,
        per_criterion: bool = True,
        criterion_workers: int = 2,
        max_retries: int = 1,
        cwd: str | None = None,
        extra_env: Mapping[str, str] | None = None,
    ) -> None:
        self.command = tuple(shlex.split(command) if isinstance(command, str) else command)
        if not self.command or not self.command[0]:
            raise ValueError("CLI judge command is required.")
        if any(not isinstance(arg, str) for arg in self.command):
            raise ValueError("CLI judge command arguments must be strings.")
        if timeout_seconds <= 0:
            raise ValueError("CLI judge timeout must be positive.")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.per_criterion = per_criterion
        self.criterion_workers = criterion_workers
        self.max_retries = max(0, max_retries)
        self.cwd = cwd
        self.extra_env = dict(extra_env) if extra_env is not None else None
        self.last_usage = self._EMPTY_USAGE.copy()

    def _run_command(self, prompt: str) -> str:
        use_output_file = any("{output_file}" in arg for arg in self.command)
        with tempfile.TemporaryDirectory() if use_output_file else nullcontext() as directory:
            output_file = Path(directory) / "findings.json" if directory is not None else None
            command = [arg.replace("{model}", self.model or "") for arg in self.command]
            if output_file is not None:
                output_file.touch()
                command = [arg.replace("{output_file}", str(output_file)) for arg in command]
            result = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                encoding="utf-8",
                timeout=self.timeout_seconds,
                cwd=self.cwd,
                env=None if self.extra_env is None else {**os.environ, **self.extra_env},
                check=True,
            )
            if output_file is not None and output_file.exists():
                content = output_file.read_text(encoding="utf-8")
                if content.strip():
                    return content
            return result.stdout

    def propose_findings(
        self,
        document: ParsedDocument,
        rubric: RubricPack,
        evidence: tuple[PrimaryEvidence, ...],
    ) -> list[RawClaimFinding]:
        started = time.monotonic()
        usage = self._EMPTY_USAGE.copy()
        usage_lock = threading.Lock()

        def propose(criteria: tuple[RubricCriterion, ...]) -> list[RawClaimFinding]:
            prompt = (
                f"{_build_system_prompt(criteria)}\n\n"
                f"{_build_user_prompt(document, rubric, criteria, evidence)}"
            )
            for attempt in range(self.max_retries + 1):
                output = ""
                try:
                    output = self._run_command(prompt)
                except subprocess.CalledProcessError as exc:
                    if attempt == self.max_retries:
                        raise RuntimeError(f"CLI judge exited with status {exc.returncode}.") from None
                except subprocess.TimeoutExpired:
                    if attempt == self.max_retries:
                        raise RuntimeError(
                            f"CLI judge timed out after {self.timeout_seconds} seconds."
                        ) from None
                except OSError as exc:
                    raise RuntimeError(f"CLI judge command could not run ({exc.strerror}).") from None
                except UnicodeError:
                    raise RuntimeError("CLI judge could not exchange UTF-8 text.") from None
                else:
                    break
                finally:
                    with usage_lock:
                        usage["calls"] += 1
                        usage["prompt_chars"] += len(prompt)
                        usage["output_chars"] += len(output)
            try:
                return findings_from_dicts(_parse_llm_json(output))
            except (TypeError, ValueError):
                raise RuntimeError("CLI judge returned invalid findings JSON.") from None

        try:
            return _propose_by_criterion(
                rubric.criteria,
                propose,
                per_criterion=self.per_criterion,
                criterion_workers=self.criterion_workers,
            )
        finally:
            usage["duration_s"] = time.monotonic() - started
            self.last_usage = usage


def load_primary_evidence(path: str | Path | None) -> tuple[PrimaryEvidence, ...]:
    """Load structured PrimaryEvidence items from JSON list or {'evidence': [...]}."""
    if path is None:
        return ()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["evidence"] if isinstance(raw, dict) and "evidence" in raw else raw
    if not isinstance(items, list):
        raise ValueError("Evidence JSON must be a list or object with 'evidence' list")
    out: list[PrimaryEvidence] = []
    for item in items:
        out.append(
            PrimaryEvidence(
                id=str(item["id"]),
                title=str(item["title"]),
                source=str(item["source"]),
                published_at=str(item.get("published_at") or ""),
                excerpt=str(item["excerpt"]),
                url=str(item.get("url") or ""),
            )
        )
    return tuple(out)


def findings_from_dicts(items: list[dict[str, Any]]) -> list[RawClaimFinding]:
    """Convert raw JSON finding objects into typed RawClaimFinding records."""
    out: list[RawClaimFinding] = []
    for idx, item in enumerate(items, 1):
        score_raw = item.get("score")
        out.append(
            RawClaimFinding(
                criterion_id=str(item.get("criterion_id") or ""),
                claim_id=str(item.get("claim_id") or f"C{idx:02d}"),
                claim_text=str(item.get("claim_text") or ""),
                source_quote=str(item.get("source_quote") or ""),
                proposed_verdict=str(item.get("proposed_verdict") or "mu_unresolved"),
                rationale=str(item.get("rationale") or ""),
                score=float(score_raw) if score_raw is not None else 0.0,
                evidence_ids=tuple(
                    str(x).strip()
                    for x in (item.get("evidence_ids") or [])
                    if x is not None and str(x).strip()
                ),
                evidence_quote=str(item.get("evidence_quote") or ""),
                missing_evidence_fields=tuple(
                    str(x).strip()
                    for x in (item.get("missing_evidence_fields") or [])
                    if x is not None and str(x).strip()
                ),
            )
        )
    return out


def _heuristic_offline_findings(
    document: ParsedDocument,
    rubric: RubricPack,
) -> list[RawClaimFinding]:
    """Fallback deterministic structural checks when --findings JSON is omitted offline."""
    findings: list[RawClaimFinding] = []
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", document.raw_text.replace("\n", " "))
        if len(s.strip()) >= 20
    ]
    sample_quote = sentences[0] if sentences else document.raw_text[:80].strip()
    for idx, criterion in enumerate(rubric.criteria, 1):
        quote = sentences[idx - 1] if idx - 1 < len(sentences) else sample_quote
        missing = ("external_primary_evidence",) if criterion.requires_primary_evidence else ()
        findings.append(
            RawClaimFinding(
                criterion_id=criterion.id,
                claim_id=f"AUTO-{idx:02d}",
                claim_text=f"Structural check for '{criterion.title}' on {document.source_name}.",
                source_quote=quote,
                proposed_verdict="mu_unresolved",
                rationale=(
                    "Offline structural pass without external findings payload; verbatim excerpt anchored "
                    "and marked MU pending full rubric evaluation."
                ),
                score=5.0 if not missing else 4.0,
                evidence_ids=(),
                evidence_quote="",
                missing_evidence_fields=missing,
            )
        )
    return findings


def summarize_audits(
    rubric: RubricPack,
    audits: list[ClaimAudit],
) -> tuple[list[CriterionScore], float | None, dict[str, int]]:
    """Aggregate scores against the full rubric weight, plus verdict and coverage counts."""
    criterion_scores: list[CriterionScore] = []
    weighted_sum = 0.0
    total_rubric_weight = sum(crit.weight for crit in rubric.criteria)

    for crit in rubric.criteria:
        c_audits = [a for a in audits if a.criterion_id == crit.id]
        verified = [a for a in c_audits if not a.quarantined]
        quarantined_cnt = sum(1 for a in c_audits if a.quarantined)
        mu_cnt = sum(1 for a in verified if a.effective_verdict == "mu_unresolved")
        avg_score = (
            round(sum(a.score for a in verified) / len(verified), 2) if verified else None
        )
        if avg_score is not None:
            weighted_sum += avg_score * crit.weight
        criterion_scores.append(
            CriterionScore(
                criterion_id=crit.id,
                title=crit.title,
                weight=crit.weight,
                score=avg_score,
                verified_count=len(verified),
                quarantined_count=quarantined_cnt,
                mu_count=mu_cnt,
            )
        )

    covered_weight = sum(
        crit.weight for cs, crit in zip(criterion_scores, rubric.criteria) if cs.score is not None
    )
    overall = (
        round(weighted_sum / total_rubric_weight, 2)
        if covered_weight > 0 and total_rubric_weight > 0
        else None
    )
    counts = {
        "total_findings": len(audits),
        "verified": sum(1 for a in audits if not a.quarantined),
        "quarantined": sum(1 for a in audits if a.quarantined),
        "supported": sum(1 for a in audits if not a.quarantined and a.effective_verdict == "supported"),
        "partially_supported": sum(
            1 for a in audits if not a.quarantined and a.effective_verdict == "partially_supported"
        ),
        "contradicted": sum(
            1 for a in audits if not a.quarantined and a.effective_verdict == "contradicted"
        ),
        "mu_unresolved": sum(
            1 for a in audits if not a.quarantined and a.effective_verdict == "mu_unresolved"
        ),
        "mu_enforced": sum(1 for a in audits if a.mu_enforced),
        "criteria_total": len(rubric.criteria),
        "criteria_covered": sum(1 for cs in criterion_scores if cs.verified_count > 0),
        "criteria_uncovered": sum(1 for cs in criterion_scores if cs.verified_count == 0),
        "coverage_weight_pct": (
            int(round((covered_weight / total_rubric_weight) * 100.0)) if total_rubric_weight > 0 else 0
        ),
    }
    return criterion_scores, overall, counts


def evaluate_document(
    document: ParsedDocument,
    rubric: RubricPack,
    *,
    mode: str = "offline",
    evidence: tuple[PrimaryEvidence, ...] = (),
    findings: list[RawClaimFinding] | None = None,
    judge: JudgeBackend | None = None,
    per_criterion: bool = True,
) -> EvaluationReport:
    """Run rubric evaluation and gate every finding through deterministic verification."""
    if mode not in ("offline", "llm"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'offline' or 'llm'")

    if mode == "offline":
        raw_findings = (
            list(findings)
            if findings is not None
            else _heuristic_offline_findings(document, rubric)
        )
    else:
        backend = judge if judge is not None else OpenAICompatibleJudge(per_criterion=per_criterion)
        raw_findings = backend.propose_findings(document, rubric, evidence)

    crit_map = rubric.criterion_map()
    ev_map = {e.id: e for e in evidence}

    audits: list[ClaimAudit] = []
    for raw in raw_findings:
        criterion = crit_map.get(raw.criterion_id)
        if criterion is None:
            audits.append(
                ClaimAudit(
                    claim_id=raw.claim_id,
                    criterion_id=raw.criterion_id,
                    claim_text=raw.claim_text,
                    source_quote=raw.source_quote,
                    proposed_verdict=raw.proposed_verdict,
                    effective_verdict="mu_unresolved",
                    rationale=raw.rationale,
                    score=0.0,
                    quote_verified=False,
                    quote_start=None,
                    quote_end=None,
                    evidence_ids=tuple(raw.evidence_ids),
                    evidence_quote=raw.evidence_quote,
                    evidence_verified=False,
                    missing_evidence_fields=tuple(raw.missing_evidence_fields),
                    mu_enforced=False,
                    quarantined=True,
                    quarantine_reason=f"unknown_criterion_id:{raw.criterion_id}",
                )
            )
            continue
        audits.append(verify_claim(raw, document, criterion, ev_map))

    criterion_scores, overall, counts = summarize_audits(rubric, audits)

    return EvaluationReport(
        tool_version=VERSION,
        mode=mode,
        rubric_id=rubric.id,
        rubric_version=rubric.version,
        rubric_title=rubric.title,
        domain=rubric.domain,
        source_name=document.source_name,
        source_sha256=document.sha256,
        section_count=len(document.sections),
        overall_score=overall,
        counts=counts,
        criterion_scores=tuple(criterion_scores),
        claims=tuple(audits),
        primary_evidence=tuple(evidence),
    )
