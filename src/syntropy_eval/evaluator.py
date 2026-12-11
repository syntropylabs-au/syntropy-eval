"""Evaluation orchestration with pluggable offline/LLM judges behind the grounding gate."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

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

VERSION = "0.5.0"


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
        system_msg = (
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
            "(4) If 'evidence_ids' is non-empty, copy 'evidence_quote' VERBATIM from that primary_evidence item's "
            "'excerpt'; otherwise set 'evidence_quote' to \"\". "
            "(5) NEVER invent numbers, p-values, percentages, or currency figures in 'claim_text' or 'rationale' "
            "that do not appear in document_text or cited primary_evidence."
        )
        user_payload = {
            "rubric": {"id": rubric.id, "title": rubric.title, "criteria": criteria_block},
            "primary_evidence": evidence_block,
            "document_text": document.raw_text,
        }
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": json.dumps(user_payload)},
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
        if not self.per_criterion or len(rubric.criteria) <= 1:
            return _dedupe_claim_ids(
                self._propose_for_criteria(document, rubric, rubric.criteria, evidence)
            )
        workers = max(1, min(self.criterion_workers, len(rubric.criteria)))
        if workers == 1:
            collected: list[RawClaimFinding] = []
            for criterion in rubric.criteria:
                collected.extend(
                    self._propose_for_criteria(document, rubric, (criterion,), evidence)
                )
            return _dedupe_claim_ids(collected)

        per_crit_results: list[list[RawClaimFinding]] = [[] for _ in rubric.criteria]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(
                    self._propose_for_criteria, document, rubric, (criterion,), evidence
                ): idx
                for idx, criterion in enumerate(rubric.criteria)
            }
            for fut in concurrent.futures.as_completed(future_to_idx):
                per_crit_results[future_to_idx[fut]] = fut.result()

        collected = [f for items in per_crit_results for f in items]
        return _dedupe_claim_ids(collected)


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
    """Aggregate criterion-level scores, weighted overall score, and verdict counts."""
    criterion_scores: list[CriterionScore] = []
    weighted_sum = 0.0
    weight_total = 0.0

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
            weight_total += crit.weight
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

    overall = round(weighted_sum / weight_total, 2) if weight_total > 0 else None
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
