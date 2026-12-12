"""Core data models and verdict taxonomy for syntropy-eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

VERDICTS: tuple[str, ...] = (
    "supported",
    "partially_supported",
    "contradicted",
    "mu_unresolved",
)

PANEL_STATUSES: tuple[str, ...] = (
    "consensus",
    "thematic_consensus",
    "disputed",
    "unique",
)

CHECK_TYPES: tuple[str, ...] = (
    "text_rigor",
    "claim_vs_evidence",
    "denominator_check",
    "ethics_3rs",
    "uncertainty_mu",
)

ALLOWED_DOMAINS: tuple[str, ...] = (
    "biomedical",
    "journal_club",
    "public_policy",
    "general",
)


@dataclass(frozen=True)
class DocumentSection:
    """Structured section or timestamped segment extracted from an input document."""

    index: int
    heading: str
    timestamp: str | None
    content: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class ParsedDocument:
    """Ingested source document with normalized text and SHA-256 receipt."""

    source_name: str
    format_kind: str
    raw_text: str
    sha256: str
    sections: tuple[DocumentSection, ...]


@dataclass(frozen=True)
class RubricCriterion:
    """Single scored evaluation criterion defined in a YAML rubric pack."""

    id: str
    title: str
    weight: float
    check_type: str
    requires_primary_evidence: bool
    description: str
    guidance: tuple[str, ...] = ()


@dataclass(frozen=True)
class RubricPack:
    """Validated versioned evaluation rubric pack."""

    id: str
    version: str
    domain: str
    title: str
    description: str
    criteria: tuple[RubricCriterion, ...]

    def criterion_map(self) -> dict[str, RubricCriterion]:
        return {c.id: c for c in self.criteria}


@dataclass(frozen=True)
class PrimaryEvidence:
    """External primary-source record used to audit claims."""

    id: str
    title: str
    source: str
    published_at: str
    excerpt: str
    url: str = ""


@dataclass(frozen=True)
class RawClaimFinding:
    """Unverified claim audit candidate emitted by an evaluator or fixture."""

    criterion_id: str
    claim_id: str
    claim_text: str
    source_quote: str
    proposed_verdict: str
    rationale: str
    score: float
    evidence_ids: tuple[str, ...] = ()
    evidence_quote: str = ""
    missing_evidence_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClaimAudit:
    """Deterministically verified or quarantined claim audit record."""

    claim_id: str
    criterion_id: str
    claim_text: str
    source_quote: str
    proposed_verdict: str
    effective_verdict: str
    rationale: str
    score: float
    quote_verified: bool
    quote_start: int | None
    quote_end: int | None
    evidence_ids: tuple[str, ...]
    evidence_quote: str
    evidence_verified: bool
    missing_evidence_fields: tuple[str, ...]
    mu_enforced: bool
    quarantined: bool
    quarantine_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CriterionScore:
    """Aggregated criterion summary with a score only when verified claims exist."""

    criterion_id: str
    title: str
    weight: float
    score: float | None
    verified_count: int
    quarantined_count: int
    mu_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReviewerSummary:
    """Execution and grounding summary for a single reviewer in a panel run."""

    name: str
    model: str
    provider: str
    status: str
    elapsed_seconds: float
    verified_count: int
    quarantined_count: int
    overall_score: float | None
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PanelClaimDetail:
    """Attribution and verdict agreement metadata for an aggregated panel finding."""

    panel_claim_id: str
    criterion_id: str
    panel_status: str
    reviewers: tuple[str, ...]
    reviewer_verdicts: dict[str, str]
    reviewer_scores: dict[str, float]
    effective_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "panel_claim_id": self.panel_claim_id,
            "criterion_id": self.criterion_id,
            "panel_status": self.panel_status,
            "reviewers": list(self.reviewers),
            "reviewer_verdicts": dict(self.reviewer_verdicts),
            "reviewer_scores": dict(self.reviewer_scores),
            "effective_verdict": self.effective_verdict,
        }


@dataclass(frozen=True)
class CriterionReviewerComparison:
    """Per-criterion score and verdict alignment across succeeded panel reviewers."""

    criterion_id: str
    title: str
    reviewer_scores: dict[str, float | None]
    reviewer_verdicts: dict[str, tuple[str, ...]]
    score_spread: float | None
    agreement: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "title": self.title,
            "reviewer_scores": dict(self.reviewer_scores),
            "reviewer_verdicts": {k: list(v) for k, v in self.reviewer_verdicts.items()},
            "score_spread": self.score_spread,
            "agreement": self.agreement,
        }


@dataclass(frozen=True)
class PanelSummary:
    """Parallel panel metadata summarizing participating reviewers and claim agreement."""

    reviewers: tuple[ReviewerSummary, ...]
    panel_claims: tuple[PanelClaimDetail, ...]
    counts: dict[str, int]
    criterion_comparisons: tuple[CriterionReviewerComparison, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "reviewers": [r.to_dict() for r in self.reviewers],
            "panel_claims": [c.to_dict() for c in self.panel_claims],
            "counts": dict(self.counts),
            "criterion_comparisons": [c.to_dict() for c in self.criterion_comparisons],
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Verification-gated audit report scored against the full rubric weight.

    Counts include criterion totals and the rounded percentage of rubric weight
    covered by criteria with at least one verified finding.
    """

    tool_version: str
    mode: str
    rubric_id: str
    rubric_version: str
    rubric_title: str
    domain: str
    source_name: str
    source_sha256: str
    section_count: int
    overall_score: float | None
    counts: dict[str, int]
    criterion_scores: tuple[CriterionScore, ...]
    claims: tuple[ClaimAudit, ...]
    primary_evidence: tuple[PrimaryEvidence, ...] = field(default_factory=tuple)
    panel: PanelSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "tool_version": self.tool_version,
            "mode": self.mode,
            "rubric_id": self.rubric_id,
            "rubric_version": self.rubric_version,
            "rubric_title": self.rubric_title,
            "domain": self.domain,
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "section_count": self.section_count,
            "overall_score": self.overall_score,
            "counts": dict(self.counts),
            "criterion_scores": [c.to_dict() for c in self.criterion_scores],
            "claims": [c.to_dict() for c in self.claims],
            "primary_evidence": [asdict(e) for e in self.primary_evidence],
        }
        if self.panel is not None:
            data["panel"] = self.panel.to_dict()
        return data
