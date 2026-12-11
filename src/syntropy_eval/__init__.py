"""syntropy-eval: evidence-grounded rubric evaluation and MU claim verification."""

from .connectors import (
    budget_document_text,
    fetch_pmc_document,
    fetch_youtube_transcript,
    ingest_pdf_file,
    parse_subtitle_text,
)
from .evaluator import OpenAICompatibleJudge, evaluate_document
from .grounding import verify_claim
from .ingest import ingest_file, ingest_text
from .models import (
    ClaimAudit,
    CriterionReviewerComparison,
    CriterionScore,
    DocumentSection,
    EvaluationReport,
    PANEL_STATUSES,
    PanelClaimDetail,
    PanelSummary,
    ParsedDocument,
    PrimaryEvidence,
    RawClaimFinding,
    ReviewerSummary,
    RubricCriterion,
    RubricPack,
    VERDICTS,
)
from .panel import (
    FixtureJudge,
    ReviewerSpec,
    evaluate_panel,
    load_panel_config,
    load_panel_findings,
    make_openai_compatible_reviewer,
)
from .report import render_report_html, verify_report_dir, write_report_bundle
from .rubric import load_rubric, validate_rubric

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "VERDICTS",
    "PANEL_STATUSES",
    "DocumentSection",
    "ParsedDocument",
    "RubricCriterion",
    "RubricPack",
    "PrimaryEvidence",
    "RawClaimFinding",
    "ClaimAudit",
    "CriterionScore",
    "CriterionReviewerComparison",
    "ReviewerSummary",
    "PanelClaimDetail",
    "PanelSummary",
    "EvaluationReport",
    "ReviewerSpec",
    "FixtureJudge",
    "make_openai_compatible_reviewer",
    "load_panel_config",
    "load_panel_findings",
    "evaluate_panel",
    "budget_document_text",
    "fetch_pmc_document",
    "fetch_youtube_transcript",
    "ingest_pdf_file",
    "parse_subtitle_text",
    "ingest_text",
    "ingest_file",
    "load_rubric",
    "validate_rubric",
    "verify_claim",
    "OpenAICompatibleJudge",
    "evaluate_document",
    "render_report_html",
    "write_report_bundle",
    "verify_report_dir",
]
