"""Command-line interface for syntropy-eval."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .connectors import (
    DEFAULT_MAX_CHARS,
    auto_fetch_trial_evidence,
    budget_document_text,
    fetch_pmc_document,
    fetch_youtube_transcript,
    ingest_pdf_file,
    parse_subtitle_text,
)
from .evaluator import SubprocessCLIBackend, evaluate_document, findings_from_dicts, load_primary_evidence
from .ingest import ingest_file, ingest_text
from .models import ParsedDocument, PrimaryEvidence
from .panel import evaluate_panel, load_panel_config, load_panel_findings
from .report import verify_report_dir, write_report_bundle
from .rubric import load_rubric
from .server import create_workbench_server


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


def _add_source_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", default=None, help="Path to local Markdown/text/transcript/subtitle/PDF file.")
    parser.add_argument("--pmc-id", default=None, help="Open-access PubMed Central ID (e.g. PMC13850278).")
    parser.add_argument("--youtube-url", default=None, help="YouTube video URL or 11-character ID.")
    parser.add_argument("--pdf", default=None, help="Path to local PDF document.")
    parser.add_argument(
        "--max-chars",
        type=int,
        default=DEFAULT_MAX_CHARS,
        help=f"Maximum document character budget before section-prioritized truncation (default: {DEFAULT_MAX_CHARS}).",
    )
    parser.add_argument(
        "--verify-trials",
        action="store_true",
        default=False,
        help="Auto-detect NCT trial IDs in the document and attach ClinicalTrials.gov v2 registry records as primary evidence.",
    )


def _merge_trial_evidence(
    base_evidence: tuple[PrimaryEvidence, ...],
    doc: ParsedDocument,
    verify_trials: bool,
) -> tuple[PrimaryEvidence, ...]:
    if not verify_trials:
        return base_evidence
    auto_ev = auto_fetch_trial_evidence(doc)
    merged: list[PrimaryEvidence] = list(base_evidence)
    seen = {ev.id for ev in merged}
    for ev in auto_ev:
        if ev.id not in seen:
            seen.add(ev.id)
            merged.append(ev)
    return tuple(merged)


def _load_source_document(args: argparse.Namespace) -> ParsedDocument:
    chosen = [
        flag
        for flag, val in (
            ("--input", args.input),
            ("--pmc-id", args.pmc_id),
            ("--youtube-url", args.youtube_url),
            ("--pdf", args.pdf),
        )
        if val
    ]
    if len(chosen) != 1:
        raise ValueError("Specify exactly one of --input, --pmc-id, --youtube-url, or --pdf.")

    max_chars = int(args.max_chars)
    if args.pmc_id:
        return fetch_pmc_document(args.pmc_id, max_chars=max_chars)
    if args.youtube_url:
        return fetch_youtube_transcript(args.youtube_url, max_chars=max_chars)
    if args.pdf:
        return ingest_pdf_file(args.pdf, max_chars=max_chars)

    in_path = Path(args.input)
    suffix = in_path.suffix.lower()
    if suffix == ".pdf":
        return ingest_pdf_file(in_path, max_chars=max_chars)
    if suffix in (".vtt", ".srt"):
        doc = parse_subtitle_text(in_path.read_text(encoding="utf-8"), source_name=in_path.name)
        return ingest_text(budget_document_text(doc.raw_text, max_chars=max_chars), source_name=in_path.name)
    doc = ingest_file(in_path)
    bounded = budget_document_text(doc.raw_text, max_chars=max_chars)
    return ingest_text(bounded, source_name=doc.source_name) if bounded != doc.raw_text else doc


def _cmd_run(args: argparse.Namespace) -> int:
    judge = None
    if args.backend == "cli":
        command = args.cli_cmd or os.environ.get("SYNTROPY_EVAL_CLI_CMD")
        if not command:
            print("Use --cli-cmd or set SYNTROPY_EVAL_CLI_CMD when selecting the CLI backend.", file=sys.stderr)
            return 2
        try:
            judge = SubprocessCLIBackend(
                command=command,
                model=os.environ.get("SYNTROPY_EVAL_MODEL"),
                timeout_seconds=args.cli_timeout,
                per_criterion=args.per_criterion,
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    try:
        doc = _load_source_document(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    rubric = load_rubric(args.rubric)
    base_ev = load_primary_evidence(args.evidence) if args.evidence else ()
    evidence = _merge_trial_evidence(base_ev, doc, bool(args.verify_trials))

    raw_findings = None
    if args.findings:
        raw_json = json.loads(Path(args.findings).read_text(encoding="utf-8"))
        items = raw_json["findings"] if isinstance(raw_json, dict) and "findings" in raw_json else raw_json
        raw_findings = findings_from_dicts(items)

    try:
        report = evaluate_document(
            doc,
            rubric,
            mode=args.mode if args.backend == "auto" else "llm",
            evidence=evidence,
            findings=raw_findings,
            judge=judge,
            per_criterion=args.per_criterion,
        )
    except (RuntimeError, ValueError) as exc:
        if judge is None:
            raise
        print(str(exc), file=sys.stderr)
        return 1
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

    try:
        doc = _load_source_document(args)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    rubric = load_rubric(args.rubric)
    base_ev = load_primary_evidence(args.evidence) if args.evidence else ()
    evidence = _merge_trial_evidence(base_ev, doc, bool(args.verify_trials))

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


def _cmd_serve(args: argparse.Namespace) -> int:
    srv = create_workbench_server(
        host=args.host,
        port=int(args.port),
        runs_dir=args.runs_dir,
        rubrics_dir=args.rubrics_dir,
    )
    print(f"syntropy-eval workbench listening at http://{args.host}:{srv.server_address[1]}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="syntropy-eval",
        description="Evidence-grounded rubric evaluation and MU claim verification engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-rubric", help="Validate a YAML rubric pack.")
    p_val.add_argument("rubric", help="Path to YAML rubric file.")
    p_val.set_defaults(func=_cmd_validate_rubric)

    p_run = sub.add_parser("run", help="Run a rubric audit on a document, PMC paper, YouTube video, or PDF.")
    _add_source_arguments(p_run)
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
        "--backend",
        choices=("auto", "http", "cli"),
        default="auto",
        help="Judge backend. Auto follows --mode. Selecting http or cli enables the judge.",
    )
    p_run.add_argument("--cli-cmd", help="Judge command (defaults to SYNTROPY_EVAL_CLI_CMD).")
    p_run.add_argument(
        "--cli-timeout", type=int, default=240, help="CLI timeout per attempt in seconds (default: 240)."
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
    _add_source_arguments(p_panel)
    p_panel.add_argument("--rubric", required=True, help="Path to validated YAML rubric pack.")
    p_panel.add_argument("--evidence", default=None, help="Optional primary evidence JSON file.")
    p_panel.add_argument(
        "--panel-config",
        default=None,
        help="Path to JSON configuration for HTTP or CLI panel reviewers.",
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

    p_srv = sub.add_parser("serve", help="Start local browser workbench UI for interactive verified audits.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    p_srv.add_argument("--runs-dir", default="out/workbench", help="Directory for saved audit bundles.")
    p_srv.add_argument("--rubrics-dir", default=None, help="Optional directory containing YAML rubrics.")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
