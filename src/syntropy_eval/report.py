"""Report, CLAIM-MAP.md, SHA256SUMS serialization and offline integrity verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .models import EvaluationReport

ARTIFACT_FILES = ("report.json", "report.md", "CLAIM-MAP.md")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_report_markdown(report: EvaluationReport) -> str:
    """Render concise human-readable audit report."""
    lines = [
        f"# {report.rubric_title} — Audit Report",
        "",
        f"- **Source:** `{report.source_name}` (`sha256:{report.source_sha256[:12]}...`, `{report.section_count}` sections)",
        f"- **Rubric:** `{report.rubric_id}` v{report.rubric_version} (`{report.domain}`)",
        f"- **Mode:** `{report.mode}` · **Tool:** `syntropy-eval` v{report.tool_version}",
        f"- **Overall Weighted Score:** `{report.overall_score if report.overall_score is not None else 'N/A'}/10`",
        "",
        "## Grounding & Verdict Summary",
        "",
        f"- Total Findings Audited: **{report.counts['total_findings']}**",
        f"- Verified Claims Passed Gate: **{report.counts['verified']}**",
        f"- Auto-Quarantined (Ungrounded): **{report.counts['quarantined']}**",
        f"- Verdicts: `supported={report.counts['supported']}`, "
        f"`partially_supported={report.counts['partially_supported']}`, "
        f"`contradicted={report.counts['contradicted']}`, "
        f"`mu_unresolved={report.counts['mu_unresolved']}` (`mu_enforced={report.counts['mu_enforced']}`)",
    ]
    if report.panel is not None:
        pc = report.panel.counts
        lines.extend(
            [
                f"- Panel Agreement: `consensus={pc['consensus']}`, "
                f"`disputed={pc['disputed']}` (auto-MU), `unique={pc['unique']}` "
                f"across **{pc['reviewers_succeeded']}/{pc['reviewers_total']}** reviewers",
                "",
                "## Reviewer Panel Summary",
                "",
                "| Reviewer | Provider / Model | Status | Runtime | Verified | Quarantined | Score (/10) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for rs in report.panel.reviewers:
            prov_model = f"{rs.provider}/{rs.model}" if rs.provider else (rs.model or "custom")
            r_score = f"{rs.overall_score:.2f}" if rs.overall_score is not None else "N/A"
            lines.append(
                f"| `{rs.name}` | `{prov_model}` | **{rs.status}** | {rs.elapsed_seconds:.2f}s | "
                f"{rs.verified_count} | {rs.quarantined_count} | {r_score} |"
            )

    lines.extend(
        [
            "",
            "## Criterion Scores",
            "",
            "| Criterion | Weight | Score (/10) | Verified | Quarantined | MU |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cs in report.criterion_scores:
        sc = f"{cs.score:.2f}" if cs.score is not None else "N/A"
        lines.append(
            f"| {cs.title} (`{cs.criterion_id}`) | {cs.weight:.2f} | {sc} | {cs.verified_count} | {cs.quarantined_count} | {cs.mu_count} |"
        )

    lines.extend(["", "## Verified Audit Findings", ""])
    verified = [c for c in report.claims if not c.quarantined]
    if not verified:
        lines.append("_No verified findings passed the grounding gate._")
    panel_lookup = (
        {d.panel_claim_id: d for d in report.panel.panel_claims}
        if report.panel is not None
        else {}
    )
    for c in verified:
        ev_str = ", ".join(c.evidence_ids) if c.evidence_ids else "None"
        mu_note = " *(MU enforced: missing evidence)*" if c.mu_enforced else ""
        badge = ""
        detail = panel_lookup.get(c.claim_id)
        if detail is not None:
            r_list = ", ".join(detail.reviewers)
            if detail.panel_status == "consensus":
                badge = f" `[CONSENSUS: {r_list}]`"
            elif detail.panel_status == "disputed":
                badge = f" `[DISPUTED -> MU: {r_list}]`"
            else:
                badge = f" `[UNIQUE: {r_list}]`"
        lines.extend(
            [
                f"### {c.claim_id} — `{c.effective_verdict}`{badge}{mu_note} (`{c.score:.1f}/10`, criterion `{c.criterion_id}`)",
                f"- **Claim:** {c.claim_text}",
                f"- **Verified Source Quote (`[{c.quote_start}:{c.quote_end}]`):** > {c.source_quote}",
                f"- **Primary Evidence IDs:** `{ev_str}`",
                f"- **Audit Rationale:** {c.rationale}",
            ]
        )
        if c.missing_evidence_fields:
            lines.append(
                f"- **Unresolved Gaps (`MU`):** {', '.join(c.missing_evidence_fields)}"
            )
        lines.append("")

    quarantined = [c for c in report.claims if c.quarantined]
    if quarantined:
        lines.extend(["## Quarantined Findings (Blocked by Grounding Gate)", ""])
        for c in quarantined:
            lines.append(
                f"- **{c.claim_id}** (`{c.criterion_id}`): Blocked (`{c.quarantine_reason}`) — proposed `{c.proposed_verdict}`; claim: {c.claim_text}"
            )
        lines.append("")

    return "\n".join(lines)


def render_claim_map(report: EvaluationReport) -> str:
    """Render 1-to-1 claim-to-verification map following deterministic offset accounting."""
    has_panel = report.panel is not None
    panel_lookup = (
        {d.panel_claim_id: d for d in report.panel.panel_claims}
        if report.panel is not None
        else {}
    )
    lines = [
        "# CLAIM-MAP Verification Ledger",
        "",
        f"Every audited claim from `{report.source_name}` (`sha256:{report.source_sha256}`) is mapped deterministically below.",
        "",
    ]
    if has_panel:
        lines.extend(
            [
                "| Claim ID | Criterion | Verdict | Panel | Quote Offset | Evidence Verified | Gate Status | Reason |",
                "| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
            ]
        )
    else:
        lines.extend(
            [
                "| Claim ID | Criterion | Verdict | Quote Offset | Evidence Verified | Gate Status | Reason |",
                "| :--- | :--- | :--- | :---: | :---: | :--- | :--- |",
            ]
        )
    for c in report.claims:
        offset = f"{c.quote_start}:{c.quote_end}" if c.quote_verified else "NONE"
        gate = "QUARANTINED" if c.quarantined else ("MU_ENFORCED" if c.mu_enforced else "VERIFIED")
        reason = c.quarantine_reason or (
            ",".join(c.missing_evidence_fields) if c.missing_evidence_fields else "ok"
        )
        if has_panel:
            detail = panel_lookup.get(c.claim_id)
            if detail is not None:
                panel_cell = f"{detail.panel_status} ({','.join(detail.reviewers)})"
            else:
                panel_cell = "quarantined"
            lines.append(
                f"| `{c.claim_id}` | `{c.criterion_id}` | `{c.effective_verdict}` | `{panel_cell}` | `{offset}` | `{c.evidence_verified}` | **{gate}** | `{reason}` |"
            )
        else:
            lines.append(
                f"| `{c.claim_id}` | `{c.criterion_id}` | `{c.effective_verdict}` | `{offset}` | `{c.evidence_verified}` | **{gate}** | `{reason}` |"
            )
    lines.append("")
    return "\n".join(lines)


def write_report_bundle(report: EvaluationReport, out_dir: str | Path) -> dict[str, Path]:
    """Write report.json, report.md, CLAIM-MAP.md, and SHA256SUMS to out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "report.json"
    md_path = target / "report.md"
    claim_map_path = target / "CLAIM-MAP.md"
    sums_path = target / "SHA256SUMS"

    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    claim_map_path.write_text(render_claim_map(report), encoding="utf-8")

    sum_lines = [f"{_sha256_file(target / fname)}  {fname}" for fname in ARTIFACT_FILES]
    sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    return {
        "report_json": json_path,
        "report_md": md_path,
        "claim_map": claim_map_path,
        "sha256sums": sums_path,
    }


def verify_report_dir(out_dir: str | Path) -> tuple[bool, list[str]]:
    """Verify SHA256SUMS, verified claim offsets, and CLAIM-MAP consistency offline."""
    target = Path(out_dir)
    errors: list[str] = []

    sums_path = target / "SHA256SUMS"
    if not sums_path.exists():
        return False, ["Missing SHA256SUMS"]

    expected_hashes: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line: {line!r}")
            continue
        expected_hashes[parts[1]] = parts[0]

    for fname in ARTIFACT_FILES:
        fpath = target / fname
        if not fpath.exists():
            errors.append(f"Missing artifact file: {fname}")
            continue
        if fname not in expected_hashes:
            errors.append(f"Missing checksum entry for {fname}")
            continue
        actual = _sha256_file(fpath)
        if actual != expected_hashes[fname]:
            errors.append(f"Checksum mismatch for {fname}: expected {expected_hashes[fname]}, got {actual}")

    if errors:
        return False, errors

    report_data = json.loads((target / "report.json").read_text(encoding="utf-8"))
    claim_map_text = (target / "CLAIM-MAP.md").read_text(encoding="utf-8")

    for claim in report_data.get("claims", []):
        cid = claim.get("claim_id", "")
        if f"`{cid}`" not in claim_map_text:
            errors.append(f"CLAIM-MAP.md missing claim_id {cid}")
        if not claim.get("quarantined", False):
            if not claim.get("quote_verified"):
                errors.append(f"Non-quarantined claim {cid} lacks quote_verified=True")
            if claim.get("quote_start") is None or claim.get("quote_end") is None:
                errors.append(f"Non-quarantined claim {cid} missing quote offsets")

    return len(errors) == 0, errors
