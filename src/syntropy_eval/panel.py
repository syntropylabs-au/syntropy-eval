"""Parallel multi-reviewer panel orchestration behind independent grounding gates."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from .evaluator import (
    JudgeBackend,
    OpenAICompatibleJudge,
    SubprocessCLIBackend,
    VERSION,
    evaluate_document,
    findings_from_dicts,
    summarize_audits,
)
from .models import (
    ClaimAudit,
    CriterionReviewerComparison,
    EvaluationReport,
    PanelClaimDetail,
    PanelSummary,
    ParsedDocument,
    PrimaryEvidence,
    RawClaimFinding,
    ReviewerSummary,
    RubricPack,
)

PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4.1",
        "api_key_envs": ("OPENAI_API_KEY", "SYNTROPY_EVAL_API_KEY"),
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-4-neon",
        "api_key_envs": ("GEMINI_API_KEY", "GOOGLE_API_KEY", "SYNTROPY_EVAL_API_KEY"),
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "phi4:14b",
        "api_key_envs": (),
        "default_api_key": "ollama",
    },
    "custom": {
        "base_url": "",
        "default_model": "gpt-4.1-mini",
        "api_key_envs": ("SYNTROPY_EVAL_API_KEY",),
    },
}


@dataclass(frozen=True)
class ReviewerSpec:
    """Configuration binding a named panel reviewer to a JudgeBackend."""

    name: str
    judge: JudgeBackend
    model: str = ""
    provider: str = ""


class FixtureJudge:
    """Deterministic JudgeBackend returning a preloaded sequence of RawClaimFindings."""

    def __init__(self, findings: Sequence[RawClaimFinding]) -> None:
        self._findings = list(findings)

    def propose_findings(
        self,
        document: ParsedDocument,
        rubric: RubricPack,
        evidence: tuple[PrimaryEvidence, ...],
    ) -> list[RawClaimFinding]:
        return list(self._findings)


def make_openai_compatible_reviewer(
    name: str,
    *,
    provider: str = "custom",
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    timeout_seconds: int | None = None,
    per_criterion: bool = True,
    criterion_workers: int | None = None,
) -> ReviewerSpec:
    """Construct a ReviewerSpec backed by OpenAICompatibleJudge from a provider preset."""
    if not name or not name.strip():
        raise ValueError("Reviewer name must be non-empty")
    preset = PROVIDER_PRESETS.get(provider)
    if preset is None:
        raise ValueError(
            f"Unsupported provider {provider!r}; expected one of {tuple(PROVIDER_PRESETS)}"
        )

    resolved_key = (api_key or "").strip()
    if not resolved_key and api_key_env:
        resolved_key = os.environ.get(api_key_env, "").strip()
    if not resolved_key:
        for env_name in preset["api_key_envs"]:
            candidate = os.environ.get(env_name, "").strip()
            if candidate:
                resolved_key = candidate
                break
    if not resolved_key:
        resolved_key = str(preset.get("default_api_key", ""))

    resolved_model = (model or "").strip()
    resolved_base_url = (base_url or "").strip()
    if provider == "custom":
        resolved_model = resolved_model or os.environ.get("SYNTROPY_EVAL_MODEL", "").strip()
        resolved_base_url = resolved_base_url or os.environ.get("SYNTROPY_EVAL_BASE_URL", "").strip()
        if not resolved_base_url:
            raise ValueError("Custom reviewer requires a base_url or SYNTROPY_EVAL_BASE_URL")

    resolved_model = resolved_model or str(preset["default_model"])
    resolved_base_url = resolved_base_url or str(preset["base_url"])

    judge = OpenAICompatibleJudge(
        api_key=resolved_key,
        model=resolved_model,
        base_url=resolved_base_url,
        timeout_seconds=timeout_seconds,
        per_criterion=per_criterion,
        criterion_workers=criterion_workers,
    )
    return ReviewerSpec(
        name=name.strip(),
        judge=judge,
        model=resolved_model,
        provider=provider,
    )


def make_cli_reviewer(
    name: str,
    *,
    command: Sequence[str] | str,
    model: str | None = None,
    timeout_seconds: int | None = None,
    per_criterion: bool = True,
    criterion_workers: int | None = None,
    cwd: str | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> ReviewerSpec:
    """Construct a named reviewer backed by a local CLI command."""
    if not name or not name.strip():
        raise ValueError("Reviewer name must be non-empty")
    judge = SubprocessCLIBackend(
        command=command,
        model=model,
        timeout_seconds=240 if timeout_seconds is None else timeout_seconds,
        per_criterion=per_criterion,
        criterion_workers=2 if criterion_workers is None else criterion_workers,
        cwd=cwd,
        extra_env=extra_env,
    )
    return ReviewerSpec(name=name.strip(), judge=judge, model=judge.model or "", provider="cli")


def load_panel_config(
    path: str | Path,
    *,
    per_criterion: bool = True,
) -> list[ReviewerSpec]:
    """Load reviewer specs from a panel configuration JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw["reviewers"] if isinstance(raw, dict) and "reviewers" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError("Panel config JSON must contain a non-empty list under 'reviewers'")

    specs: list[ReviewerSpec] = []
    seen_names: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each reviewer entry in panel config must be a JSON object")
        name = str(item.get("name") or "").strip()
        if not name:
            raise ValueError("Each reviewer entry requires a non-empty 'name'")
        if name in seen_names:
            raise ValueError(f"Duplicate reviewer name {name!r} in panel config")
        seen_names.add(name)

        provider = str(item.get("provider") or "custom")
        reviewer_per_criterion = bool(item.get("per_criterion", per_criterion))
        timeout = item.get("timeout_seconds")
        workers = item.get("criterion_workers")
        timeout_seconds = int(timeout) if timeout is not None else None
        criterion_workers = int(workers) if workers is not None else None
        if provider == "cli" or item.get("backend") == "cli":
            command = item.get("command")
            if not isinstance(command, (str, list)):
                raise ValueError(f"CLI reviewer {name!r} requires a command string or list")
            specs.append(
                make_cli_reviewer(
                    name,
                    command=command,
                    model=item.get("model"),
                    timeout_seconds=timeout_seconds,
                    per_criterion=reviewer_per_criterion,
                    criterion_workers=criterion_workers,
                    cwd=item.get("cwd"),
                    extra_env=item.get("env"),
                )
            )
            continue

        specs.append(
            make_openai_compatible_reviewer(
                name,
                provider=provider,
                model=item.get("model"),
                base_url=item.get("base_url"),
                api_key=item.get("api_key"),
                api_key_env=item.get("api_key_env"),
                timeout_seconds=timeout_seconds,
                per_criterion=reviewer_per_criterion,
                criterion_workers=criterion_workers,
            )
        )
    return specs


def load_panel_findings(path: str | Path) -> list[ReviewerSpec]:
    """Load multi-reviewer offline findings fixtures into FixtureJudge ReviewerSpecs."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = raw["reviewers"] if isinstance(raw, dict) and "reviewers" in raw else raw

    specs: list[ReviewerSpec] = []
    seen_names: set[str] = set()

    if isinstance(entries, dict):
        if not entries:
            raise ValueError("Panel findings 'reviewers' mapping must be non-empty")
        for name, items in entries.items():
            clean_name = str(name).strip()
            if not clean_name or clean_name in seen_names:
                raise ValueError(f"Invalid or duplicate reviewer name {name!r}")
            seen_names.add(clean_name)
            if not isinstance(items, list):
                raise ValueError(f"Findings for reviewer {clean_name!r} must be a list")
            specs.append(
                ReviewerSpec(
                    name=clean_name,
                    judge=FixtureJudge(findings_from_dicts(items)),
                    model="offline-fixture",
                    provider="fixture",
                )
            )
        return specs

    if isinstance(entries, list) and entries:
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError("Each reviewer entry must be an object")
            clean_name = str(item.get("name") or "").strip()
            if not clean_name or clean_name in seen_names:
                raise ValueError(f"Invalid or duplicate reviewer name {clean_name!r}")
            seen_names.add(clean_name)
            raw_items = item.get("findings") or []
            if not isinstance(raw_items, list):
                raise ValueError(f"Findings for reviewer {clean_name!r} must be a list")
            specs.append(
                ReviewerSpec(
                    name=clean_name,
                    judge=FixtureJudge(findings_from_dicts(raw_items)),
                    model=str(item.get("model") or "offline-fixture"),
                    provider=str(item.get("provider") or "fixture"),
                )
            )
        return specs

    raise ValueError("Panel findings JSON must define a non-empty 'reviewers' list or mapping")


def _span_overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """Compute containment overlap ratio in [0.0, 1.0] between two character spans."""
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    if inter <= 0:
        return 0.0
    min_len = max(1, min(a_end - a_start, b_end - b_start))
    return inter / min_len


def _dedupe_ordered(values: Sequence[str]) -> tuple[str, ...]:
    """Preserve insertion order while removing empty and duplicate strings."""
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        clean = str(v).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return tuple(out)


_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "were", "was", "are",
        "not", "but", "have", "has", "had", "into", "their", "they", "which", "while",
        "only", "than", "between", "within", "across", "about", "such", "more", "most",
        "some", "also", "been", "being", "both", "each", "over", "under", "does", "did",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")


def _theme_tokens(claim: ClaimAudit) -> frozenset[str]:
    words = _WORD_RE.findall(f"{claim.claim_text} {claim.rationale}".lower())
    return frozenset(w for w in words if w not in _STOPWORDS)


def _token_jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _aggregate_cluster(
    panel_claim_id: str,
    criterion_id: str,
    members: list[tuple[str, ClaimAudit]],
    *,
    cluster_kind: str = "span",
) -> tuple[ClaimAudit, PanelClaimDetail]:
    """Merge a cluster of verified reviewer findings into one panel ClaimAudit + detail."""
    rep_reviewer, rep = max(members, key=lambda pair: len(pair[1].source_quote))

    merged_ev_ids = _dedupe_ordered([eid for _, c in members for eid in c.evidence_ids])
    merged_missing = _dedupe_ordered(
        [mf for _, c in members for mf in c.missing_evidence_fields]
    )
    ev_quote = next((c.evidence_quote for _, c in members if c.evidence_quote.strip()), "")
    ev_verified = all(c.evidence_verified for _, c in members)
    avg_score = round(sum(c.score for _, c in members) / len(members), 2)

    reviewer_names = tuple(r for r, _ in members)
    reviewer_verdicts = {r: c.effective_verdict for r, c in members}
    reviewer_scores = {r: round(c.score, 2) for r, c in members}
    distinct_verdicts = {c.effective_verdict for _, c in members}

    if len(members) == 1:
        panel_status = "unique"
        effective_verdict = rep.effective_verdict
        proposed_verdict = rep.proposed_verdict
        mu_enforced = rep.mu_enforced
        rationale = f"[{rep_reviewer}] {rep.rationale}"
    elif len(distinct_verdicts) == 1:
        panel_status = "thematic_consensus" if cluster_kind == "thematic" else "consensus"
        effective_verdict = rep.effective_verdict
        proposed_verdict = rep.effective_verdict
        mu_enforced = any(c.mu_enforced for _, c in members)
        if cluster_kind == "thematic":
            rationale = " | ".join(
                f"[{r}@{c.quote_start}:{c.quote_end}: {c.effective_verdict}, {c.score:.1f}] {c.rationale}"
                for r, c in members
            )
        else:
            rationale = " | ".join(
                f"[{r}: {c.effective_verdict}, {c.score:.1f}] {c.rationale}"
                for r, c in members
            )
    else:
        panel_status = "disputed"
        effective_verdict = "mu_unresolved"
        proposed_verdict = "mu_unresolved"
        mu_enforced = True
        verdict_summary = ", ".join(f"{r}={c.effective_verdict}" for r, c in members)
        merged_missing = merged_missing + (f"panel_verdict_disagreement: {verdict_summary}",)
        rationale = " | ".join(
            f"[{r}: {c.effective_verdict}, {c.score:.1f}] {c.rationale}"
            for r, c in members
        )

    claim = ClaimAudit(
        claim_id=panel_claim_id,
        criterion_id=criterion_id,
        claim_text=rep.claim_text,
        source_quote=rep.source_quote,
        proposed_verdict=proposed_verdict,
        effective_verdict=effective_verdict,
        rationale=rationale,
        score=avg_score,
        quote_verified=True,
        quote_start=rep.quote_start,
        quote_end=rep.quote_end,
        evidence_ids=merged_ev_ids,
        evidence_quote=ev_quote,
        evidence_verified=ev_verified,
        missing_evidence_fields=merged_missing,
        mu_enforced=mu_enforced,
        quarantined=False,
        quarantine_reason=None,
    )
    detail = PanelClaimDetail(
        panel_claim_id=panel_claim_id,
        criterion_id=criterion_id,
        panel_status=panel_status,
        reviewers=reviewer_names,
        reviewer_verdicts=reviewer_verdicts,
        reviewer_scores=reviewer_scores,
        effective_verdict=effective_verdict,
    )
    return claim, detail


def evaluate_panel(
    document: ParsedDocument,
    rubric: RubricPack,
    reviewers: Sequence[ReviewerSpec],
    *,
    evidence: tuple[PrimaryEvidence, ...] = (),
    max_workers: int | None = None,
    overlap_threshold: float = 0.35,
    thematic_threshold: float = 0.28,
    fail_fast: bool = False,
    mode: str = "panel",
) -> EvaluationReport:
    """Run multiple reviewers concurrently, ground each independently, and aggregate."""
    if not reviewers:
        raise ValueError("reviewers must be non-empty")

    seen_names: set[str] = set()
    for spec in reviewers:
        if not spec.name or not spec.name.strip():
            raise ValueError("Each ReviewerSpec requires a non-empty name")
        if spec.name in seen_names:
            raise ValueError(f"Duplicate reviewer name {spec.name!r}")
        seen_names.add(spec.name)

    def _run_one(spec: ReviewerSpec) -> tuple[EvaluationReport, float, int, int]:
        t0 = time.monotonic()
        rep = evaluate_document(
            document,
            rubric,
            mode="llm",
            evidence=evidence,
            judge=spec.judge,
        )
        usage = getattr(spec.judge, "last_usage", None) or {}
        return (
            rep,
            round(time.monotonic() - t0, 2),
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )

    worker_count = max_workers if max_workers is not None else min(len(reviewers), 8)
    raw_results: dict[str, tuple[EvaluationReport | None, float, str | None, int, int]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, worker_count)) as pool:
        future_map: dict[concurrent.futures.Future[tuple[EvaluationReport, float, int, int]], ReviewerSpec] = {}
        start_times: dict[str, float] = {}
        for spec in reviewers:
            start_times[spec.name] = time.monotonic()
            fut = pool.submit(_run_one, spec)
            future_map[fut] = spec

        for fut in concurrent.futures.as_completed(future_map):
            spec = future_map[fut]
            try:
                rep, elapsed, p_tok, c_tok = fut.result()
                raw_results[spec.name] = (rep, elapsed, None, p_tok, c_tok)
            except Exception as exc:
                if fail_fast:
                    raise
                elapsed = round(time.monotonic() - start_times[spec.name], 2)
                raw_results[spec.name] = (None, elapsed, f"{type(exc).__name__}: {exc}", 0, 0)

    reviewer_summaries: list[ReviewerSummary] = []
    succeeded: list[tuple[int, ReviewerSpec, EvaluationReport]] = []

    for idx, spec in enumerate(reviewers):
        rep, elapsed, err, p_tok, c_tok = raw_results[spec.name]
        if rep is None:
            reviewer_summaries.append(
                ReviewerSummary(
                    name=spec.name,
                    model=spec.model,
                    provider=spec.provider,
                    status="error",
                    elapsed_seconds=elapsed,
                    verified_count=0,
                    quarantined_count=0,
                    overall_score=None,
                    error=err,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )
            )
        else:
            reviewer_summaries.append(
                ReviewerSummary(
                    name=spec.name,
                    model=spec.model,
                    provider=spec.provider,
                    status="ok",
                    elapsed_seconds=elapsed,
                    verified_count=rep.counts["verified"],
                    quarantined_count=rep.counts["quarantined"],
                    overall_score=rep.overall_score,
                    error=None,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                )
            )
            succeeded.append((idx, spec, rep))

    if not succeeded:
        err_lines = "; ".join(f"{s.name}: {s.error}" for s in reviewer_summaries)
        raise RuntimeError(f"All panel reviewers failed: {err_lines}")

    panel_audits: list[ClaimAudit] = []
    panel_details: list[PanelClaimDetail] = []
    panel_idx = 1

    for crit in rubric.criteria:
        candidates: list[tuple[int, int, str, ClaimAudit]] = []
        for r_idx, spec, rep in succeeded:
            for c in rep.claims:
                if not c.quarantined and c.criterion_id == crit.id:
                    start = c.quote_start if c.quote_start is not None else 0
                    candidates.append((start, r_idx, spec.name, c))

        candidates.sort(key=lambda item: (item[0], item[1], item[3].claim_id))

        clusters: list[list[tuple[str, ClaimAudit]]] = []
        for _, _, r_name, claim in candidates:
            c_start = claim.quote_start if claim.quote_start is not None else 0
            c_end = claim.quote_end if claim.quote_end is not None else c_start

            best_cluster: list[tuple[str, ClaimAudit]] | None = None
            best_ratio = 0.0
            for cluster in clusters:
                if any(existing_r == r_name for existing_r, _ in cluster):
                    continue
                cluster_best = max(
                    _span_overlap_ratio(
                        c_start,
                        c_end,
                        m.quote_start if m.quote_start is not None else 0,
                        m.quote_end if m.quote_end is not None else 0,
                    )
                    for _, m in cluster
                )
                if cluster_best > best_ratio:
                    best_ratio = cluster_best
                    best_cluster = cluster

            if best_cluster is not None and best_ratio >= overlap_threshold:
                best_cluster.append((r_name, claim))
            else:
                clusters.append([(r_name, claim)])

        # Pass 2: link remaining single-reviewer clusters from distinct reviewers
        # sharing identical effective_verdict and thematic claim/rationale overlap.
        cluster_kinds = ["span" for _ in clusters]
        if thematic_threshold > 0:
            merged_indices: set[int] = set()
            for i in range(len(clusters)):
                if i in merged_indices or len(clusters[i]) != 1:
                    continue
                r_a, c_a = clusters[i][0]
                tokens_a = _theme_tokens(c_a)
                matches: list[tuple[float, int]] = []
                for j in range(i + 1, len(clusters)):
                    if j in merged_indices or len(clusters[j]) != 1:
                        continue
                    r_b, c_b = clusters[j][0]
                    if r_b == r_a or c_b.effective_verdict != c_a.effective_verdict:
                        continue
                    sim = _token_jaccard(tokens_a, _theme_tokens(c_b))
                    if sim >= thematic_threshold:
                        matches.append((-sim, j))

                included_reviewers = {r_a}
                for _, j in sorted(matches):
                    r_b, c_b = clusters[j][0]
                    if r_b in included_reviewers:
                        continue
                    clusters[i].append((r_b, c_b))
                    included_reviewers.add(r_b)
                    cluster_kinds[i] = "thematic"
                    merged_indices.add(j)
            clusters = [c for idx, c in enumerate(clusters) if idx not in merged_indices]
            cluster_kinds = [k for idx, k in enumerate(cluster_kinds) if idx not in merged_indices]

        for cluster, kind in zip(clusters, cluster_kinds):
            pid = f"P{panel_idx:02d}"
            panel_idx += 1
            merged_claim, detail = _aggregate_cluster(pid, crit.id, cluster, cluster_kind=kind)
            panel_audits.append(merged_claim)
            panel_details.append(detail)

    # Preserve per-reviewer quarantined findings with unique Q-IDs for auditability.
    used_q_ids: set[str] = {c.claim_id for c in panel_audits}
    for _, spec, rep in succeeded:
        for c in rep.claims:
            if not c.quarantined:
                continue
            base_qid = f"Q-{spec.name}-{c.claim_id}"
            qid = base_qid
            suffix = 2
            while qid in used_q_ids:
                qid = f"{base_qid}-{suffix}"
                suffix += 1
            used_q_ids.add(qid)
            reason = f"{spec.name}:{c.quarantine_reason or 'quarantined'}"
            panel_audits.append(replace(c, claim_id=qid, quarantine_reason=reason))

    # Only verified clusters establish panel coverage, and all criteria carry weight.
    criterion_scores, overall, counts = summarize_audits(rubric, panel_audits)

    panel_counts = {
        "reviewers_total": len(reviewer_summaries),
        "reviewers_succeeded": sum(1 for s in reviewer_summaries if s.status == "ok"),
        "reviewers_failed": sum(1 for s in reviewer_summaries if s.status == "error"),
        "consensus": sum(1 for d in panel_details if d.panel_status == "consensus"),
        "thematic_consensus": sum(1 for d in panel_details if d.panel_status == "thematic_consensus"),
        "disputed": sum(1 for d in panel_details if d.panel_status == "disputed"),
        "unique": sum(1 for d in panel_details if d.panel_status == "unique"),
    }

    criterion_comparisons: list[CriterionReviewerComparison] = []
    for crit in rubric.criteria:
        r_scores: dict[str, float | None] = {}
        r_verdicts: dict[str, tuple[str, ...]] = {}
        non_none_scores: list[float] = []
        verdict_sets: list[frozenset[str]] = []

        for _, spec, rep in succeeded:
            cs = next((s for s in rep.criterion_scores if s.criterion_id == crit.id), None)
            sc = cs.score if cs is not None else None
            r_scores[spec.name] = sc
            if sc is not None:
                non_none_scores.append(sc)
            v_tuple = tuple(
                _dedupe_ordered(
                    [
                        c.effective_verdict
                        for c in rep.claims
                        if not c.quarantined and c.criterion_id == crit.id
                    ]
                )
            )
            r_verdicts[spec.name] = v_tuple
            if v_tuple:
                verdict_sets.append(frozenset(v_tuple))

        spread = (
            round(max(non_none_scores) - min(non_none_scores), 2)
            if len(non_none_scores) >= 2
            else None
        )
        if len(non_none_scores) == 0:
            agreement = "no_verified_findings"
        elif len(non_none_scores) == 1:
            agreement = "single_reviewer"
        else:
            common = set.intersection(*(set(vs) for vs in verdict_sets)) if verdict_sets else set()
            all_same = len(set(verdict_sets)) == 1
            if all_same or (common and spread is not None and spread <= 1.5):
                agreement = "aligned"
            else:
                agreement = "mixed"

        criterion_comparisons.append(
            CriterionReviewerComparison(
                criterion_id=crit.id,
                title=crit.title,
                reviewer_scores=r_scores,
                reviewer_verdicts=r_verdicts,
                score_spread=spread,
                agreement=agreement,
            )
        )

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
        claims=tuple(panel_audits),
        primary_evidence=tuple(evidence),
        panel=PanelSummary(
            reviewers=tuple(reviewer_summaries),
            panel_claims=tuple(panel_details),
            counts=panel_counts,
            criterion_comparisons=tuple(criterion_comparisons),
        ),
    )
