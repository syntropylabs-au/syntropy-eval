"""Command-line interface for syntropy-eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evaluator import evaluate_document, findings_from_dicts, load_primary_evidence
from .ingest import ingest_file
from .panel import evaluate_panel, load_panel_config, load_panel_findings
from .report import verify_report_dir, write_report_bundle
from .rubric import load_rubric


def _cmd_validate_rubric(args: argparse.Namespace) -> int:
    try:
        pack = load_rubric(args.rubric)
    except Exception as exc:
        print(f"INVALID RUBRIC: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "id": pack.id,
                "version": pack.version,
                "domain": pack.domain,
                "criteria_count": len(pack.criteria),
            }
        )
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    rubric = load_rubric(args.rubric)
    doc = ingest_file(args.input)
    evidence = load_primary_evidence(args.evidence) if args.evidence else ()

    raw_findings = None
    if args.findings:
        raw_json = json.loads(Path(args.findings).read_text(encoding="utf-8"))
        items = raw_json["findings"] if isinstance(raw_json, dict) and "findings" in raw_json else raw_json
        raw_findings = findings_from_dicts(items)

    report = evaluate_document(
        doc,
        rubric,
        mode=args.mode,
        evidence=evidence,
        findings=raw_findings,
        per_criterion=args.per_criterion,
    )
    paths = write_report_bundle(report, args.out_dir)
    print(
        json.dumps(
            {
                "ok": True,
                "overall_score": report.overall_score,
                "counts": report.counts,
                "out_dir": str(Path(args.out_dir)),
                "claim_map": str(paths["claim_map"]),
            }
        )
    )
    return 0


def _cmd_panel(args: argparse.Namespace) -> int:
    if bool(args.panel_config) == bool(args.panel_findings):
        print(
            "Provide exactly one of --panel-config or --panel-findings.",
            file=sys.stderr,
        )
        return 2

    rubric = load_rubric(args.rubric)
    doc = ingest_file(args.input)
    evidence = load_primary_evidence(args.evidence) if args.evidence else ()

    if args.panel_config:
        reviewers = load_panel_config(args.panel_config, per_criterion=args.per_criterion)
        panel_mode = "panel"
    else:
        reviewers = load_panel_findings(args.panel_findings)
        panel_mode = "panel-offline"

    report = evaluate_panel(
        doc,
        rubric,
        reviewers,
        evidence=evidence,
        max_workers=args.max_workers,
        overlap_threshold=args.overlap_threshold,
        fail_fast=args.fail_fast,
        mode=panel_mode,
    )
    paths = write_report_bundle(report, args.out_dir)
    print(
        json.dumps(
            {
                "ok": True,
                "overall_score": report.overall_score,
                "counts": report.counts,
                "panel_counts": report.panel.counts if report.panel else {},
                "out_dir": str(Path(args.out_dir)),
                "claim_map": str(paths["claim_map"]),
            }
        )
    )
    return 0


def _cmd_verify_report(args: argparse.Namespace) -> int:
    ok, errors = verify_report_dir(args.out_dir)
    print(json.dumps({"ok": ok, "errors": errors}))
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="syntropy-eval",
        description="Evidence-grounded rubric evaluation and MU claim verification engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-rubric", help="Validate a YAML rubric pack.")
    p_val.add_argument("rubric", help="Path to YAML rubric file.")
    p_val.set_defaults(func=_cmd_validate_rubric)

    p_run = sub.add_parser("run", help="Run a rubric audit on a document or transcript.")
    p_run.add_argument("--input", required=True, help="Path to input Markdown/text/transcript.")
    p_run.add_argument("--rubric", required=True, help="Path to validated YAML rubric pack.")
    p_run.add_argument("--evidence", default=None, help="Optional primary evidence JSON file.")
    p_run.add_argument("--findings", default=None, help="Optional offline findings JSON fixture.")
    p_run.add_argument("--out-dir", required=True, help="Output bundle directory.")
    p_run.add_argument(
        "--mode",
        choices=("offline", "llm"),
        default="offline",
        help="Evaluation mode (default: offline).",
    )
    p_run.add_argument(
        "--per-criterion",
        dest="per_criterion",
        action="store_true",
        default=True,
        help="Evaluate each rubric criterion in its own focused LLM call (default).",
    )
    p_run.add_argument(
        "--single-shot",
        dest="per_criterion",
        action="store_false",
        help="Evaluate all rubric criteria in a single LLM call.",
    )
    p_run.set_defaults(func=_cmd_run)

    p_panel = sub.add_parser(
        "panel",
        help="Run a parallel multi-reviewer panel audit and aggregate consensus/disputed findings.",
    )
    p_panel.add_argument("--input", required=True, help="Path to input Markdown/text/transcript.")
    p_panel.add_argument("--rubric", required=True, help="Path to validated YAML rubric pack.")
    p_panel.add_argument("--evidence", default=None, help="Optional primary evidence JSON file.")
    p_panel.add_argument(
        "--panel-config",
        default=None,
        help="Path to panel reviewer configuration JSON file (live endpoints).",
    )
    p_panel.add_argument(
        "--panel-findings",
        default=None,
        help="Path to multi-reviewer offline findings JSON fixture.",
    )
    p_panel.add_argument("--out-dir", required=True, help="Output bundle directory.")
    p_panel.add_argument(
        "--per-criterion",
        dest="per_criterion",
        action="store_true",
        default=True,
        help="Evaluate each rubric criterion in its own focused LLM call (default).",
    )
    p_panel.add_argument(
        "--single-shot",
        dest="per_criterion",
        action="store_false",
        help="Evaluate all rubric criteria in a single LLM call per reviewer.",
    )
    p_panel.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.35,
        help="Minimum quote span containment overlap [0-1] to cluster reviewer claims (default: 0.35).",
    )
    p_panel.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Maximum concurrent reviewer threads (default: min(reviewers, 8)).",
    )
    p_panel.add_argument(
        "--fail-fast",
        action="store_true",
        default=False,
        help="Abort immediately if any reviewer raises an error instead of continuing with remaining reviewers.",
    )
    p_panel.set_defaults(func=_cmd_panel)

    p_ver = sub.add_parser("verify-report", help="Verify report SHA256SUMS and CLAIM-MAP integrity.")
    p_ver.add_argument("out_dir", help="Report output directory.")
    p_ver.set_defaults(func=_cmd_verify_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
