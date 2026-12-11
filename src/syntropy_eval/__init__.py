"""syntropy-eval: evidence-grounded rubric evaluation and MU claim verification."""

from .evaluator import OpenAICompatibleJudge, evaluate_document
from .grounding import verify_claim
from .ingest import ingest_file, ingest_text
from .models import (
    ClaimAudit,
    CriterionScore,
    DocumentSection,
    EvaluationReport,
    ParsedDocument,
    PrimaryEvidence,
    RawClaimFinding,
    RubricCriterion,
    RubricPack,
    VERDICTS,
)
from .report import verify_report_dir, write_report_bundle
from .rubric import load_rubric, validate_rubric

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "VERDICTS",
    "DocumentSection",
    "ParsedDocument",
    "RubricCriterion",
    "RubricPack",
    "PrimaryEvidence",
    "RawClaimFinding",
    "ClaimAudit",
    "CriterionScore",
    "EvaluationReport",
    "ingest_text",
    "ingest_file",
    "load_rubric",
    "validate_rubric",
    "verify_claim",
    "OpenAICompatibleJudge",
    "evaluate_document",
    "write_report_bundle",
    "verify_report_dir",
]
