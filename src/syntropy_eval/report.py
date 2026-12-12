"""Report, CLAIM-MAP.md, SHA256SUMS serialization and offline integrity verification."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

from .models import EvaluationReport

ARTIFACT_FILES = ("report.json", "report.md", "report.html", "CLAIM-MAP.md")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _criterion_coverage_text(counts: dict[str, int]) -> str:
    if "criteria_total" not in counts:
        return ""
    coverage = (
        f"Criterion coverage: {counts['criteria_covered']}/{counts['criteria_total']} "
        f"({counts['coverage_weight_pct']}% rubric weight)"
    )
    if counts["criteria_uncovered"] > 0:
        return f"{coverage} — incomplete coverage"
    return coverage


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
    coverage = _criterion_coverage_text(report.counts)
    if coverage:
        lines.append(f"- **{coverage}**")
    if report.panel is not None:
        pc = report.panel.counts
        has_tokens = any((rs.prompt_tokens + rs.completion_tokens) > 0 for rs in report.panel.reviewers)
        tok_header = " Tokens |" if has_tokens else ""
        tok_sep = " :---: |" if has_tokens else ""
        lines.extend(
            [
                f"- Panel Agreement: `consensus={pc['consensus']}`, "
                f"`thematic_consensus={pc.get('thematic_consensus', 0)}`, "
                f"`disputed={pc['disputed']}` (auto-MU), `unique={pc['unique']}` "
                f"across **{pc['reviewers_succeeded']}/{pc['reviewers_total']}** reviewers",
                "",
                "## Reviewer Panel Summary",
                "",
                f"| Reviewer | Provider / Model | Status | Runtime | Verified | Quarantined | Score (/10) |{tok_header}",
                f"| :--- | :--- | :---: | :---: | :---: | :---: | :---: |{tok_sep}",
            ]
        )
        for rs in report.panel.reviewers:
            prov_model = f"{rs.provider}/{rs.model}" if rs.provider else (rs.model or "custom")
            r_score = f"{rs.overall_score:.2f}" if rs.overall_score is not None else "N/A"
            tok_cell = ""
            if has_tokens:
                tot = rs.prompt_tokens + rs.completion_tokens
                tok_cell = f" {rs.prompt_tokens}+{rs.completion_tokens} ({tot}) |" if tot > 0 else " — |"
            lines.append(
                f"| `{rs.name}` | `{prov_model}` | **{rs.status}** | {rs.elapsed_seconds:.2f}s | "
                f"{rs.verified_count} | {rs.quarantined_count} | {r_score} |{tok_cell}"
            )

        if report.panel.criterion_comparisons:
            r_names = [rs.name for rs in report.panel.reviewers if rs.status == "ok"]
            cols = " | ".join(f"`{rn}`" for rn in r_names)
            seps = " | ".join(":---:" for _ in r_names)
            lines.extend(
                [
                    "",
                    "## Per-Criterion Cross-Model Alignment",
                    "",
                    f"| Criterion | {cols} | Spread | Alignment |",
                    f"| :--- | {seps} | :---: | :---: |",
                ]
            )
            for comp in report.panel.criterion_comparisons:
                cells = []
                for rn in r_names:
                    sc = comp.reviewer_scores.get(rn)
                    vs = comp.reviewer_verdicts.get(rn) or ()
                    sc_txt = f"{sc:.2f}" if sc is not None else "—"
                    v_txt = ", ".join(vs) if vs else "none"
                    cells.append(f"{sc_txt} (`{v_txt}`)")
                sp_txt = f"{comp.score_spread:.2f}" if comp.score_spread is not None else "—"
                lines.append(
                    f"| `{comp.criterion_id}` | {' | '.join(cells)} | {sp_txt} | **{comp.agreement}** |"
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
            elif detail.panel_status == "thematic_consensus":
                badge = f" `[THEMATIC CONSENSUS: {r_list}]`"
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
    coverage = _criterion_coverage_text(report.counts)
    if coverage:
        lines.extend([f"**{coverage}**", ""])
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


def _badge_class(label: str) -> str:
    norm = label.lower()
    if norm in ("supported", "consensus", "thematic_consensus", "aligned", "ok", "verified"):
        return "badge-ok"
    if norm in ("partially_supported", "single_reviewer"):
        return "badge-warn"
    if norm in ("contradicted", "quarantined", "error"):
        return "badge-bad"
    return "badge-mu"


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_report_html(report: EvaluationReport) -> str:
    """Render self-contained, light/dark-adaptive static HTML audit report (zero external deps)."""
    overall = f"{report.overall_score:.2f}/10" if report.overall_score is not None else "N/A"
    coverage = _criterion_coverage_text(report.counts)
    coverage_html = ""
    if coverage:
        coverage_class = ' class="coverage-incomplete"' if report.counts["criteria_uncovered"] else ""
        coverage_html = f"<p{coverage_class}>{_esc(coverage)}</p>"
    panel_lookup = (
        {d.panel_claim_id: d for d in report.panel.panel_claims}
        if report.panel is not None
        else {}
    )

    sections: list[str] = []

    if report.panel is not None:
        has_tokens = any((rs.prompt_tokens + rs.completion_tokens) > 0 for rs in report.panel.reviewers)
        tok_th = "<th scope=\"col\">Tokens (in+out)</th>" if has_tokens else ""
        r_rows = []
        for rs in report.panel.reviewers:
            prov_model = f"{rs.provider}/{rs.model}" if rs.provider else (rs.model or "custom")
            r_sc = f"{rs.overall_score:.2f}" if rs.overall_score is not None else "N/A"
            tot_tok = rs.prompt_tokens + rs.completion_tokens
            tok_td = f"<td>{_esc(f'{rs.prompt_tokens:,} + {rs.completion_tokens:,}')}</td>" if has_tokens and tot_tok > 0 else ("<td>—</td>" if has_tokens else "")
            r_rows.append(
                "<tr>"
                f"<th scope=\"row\"><code>{_esc(rs.name)}</code></th>"
                f"<td><code>{_esc(prov_model)}</code></td>"
                f"<td><span class=\"badge {_badge_class(rs.status)}\">{_esc(rs.status)}</span></td>"
                f"<td>{_esc(f'{rs.elapsed_seconds:.2f}s')}</td>"
                f"<td>{_esc(rs.verified_count)}</td>"
                f"<td>{_esc(rs.quarantined_count)}</td>"
                f"<td>{_esc(r_sc)}</td>"
                f"{tok_td}"
                "</tr>"
            )
        sections.append(
            "<section aria-labelledby=\"sec-panel-reviewers\">"
            "<h2 id=\"sec-panel-reviewers\">Reviewer Panel Summary</h2>"
            "<div tabindex=\"0\" role=\"region\" aria-labelledby=\"sec-panel-reviewers\" class=\"table-wrapper\">"
            "<table><thead><tr>"
            "<th scope=\"col\">Reviewer</th><th scope=\"col\">Provider / Model</th>"
            "<th scope=\"col\">Status</th><th scope=\"col\">Runtime</th>"
            "<th scope=\"col\">Verified</th><th scope=\"col\">Quarantined</th>"
            f"<th scope=\"col\">Score (/10)</th>{tok_th}"
            "</tr></thead>"
            f"<tbody>{''.join(r_rows)}</tbody></table></div></section>"
        )

        if report.panel.criterion_comparisons:
            r_names = [rs.name for rs in report.panel.reviewers if rs.status == "ok"]
            head_cols = "".join(f"<th scope=\"col\">{_esc(rn)}</th>" for rn in r_names)
            c_rows = []
            for comp in report.panel.criterion_comparisons:
                r_cells = []
                for rn in r_names:
                    sc = comp.reviewer_scores.get(rn)
                    vs = comp.reviewer_verdicts.get(rn) or ()
                    sc_txt = f"{sc:.2f}" if sc is not None else "—"
                    v_txt = ", ".join(vs) if vs else "none"
                    r_cells.append(f"<td>{_esc(sc_txt)} <code>{_esc(v_txt)}</code></td>")
                sp_txt = f"{comp.score_spread:.2f}" if comp.score_spread is not None else "—"
                c_rows.append(
                    "<tr>"
                    f"<th scope=\"row\"><code>{_esc(comp.criterion_id)}</code></th>"
                    f"{''.join(r_cells)}"
                    f"<td>{_esc(sp_txt)}</td>"
                    f"<td><span class=\"badge {_badge_class(comp.agreement)}\">{_esc(comp.agreement)}</span></td>"
                    "</tr>"
                )
            sections.append(
                "<section aria-labelledby=\"sec-alignment\">"
                "<h2 id=\"sec-alignment\">Per-Criterion Cross-Model Alignment</h2>"
                "<div tabindex=\"0\" role=\"region\" aria-labelledby=\"sec-alignment\" class=\"table-wrapper\">"
                "<table><thead><tr>"
                f"<th scope=\"col\">Criterion</th>{head_cols}"
                "<th scope=\"col\">Spread</th><th scope=\"col\">Alignment</th>"
                "</tr></thead>"
                f"<tbody>{''.join(c_rows)}</tbody></table></div></section>"
            )

    cs_rows = []
    for cs in report.criterion_scores:
        sc = f"{cs.score:.2f}" if cs.score is not None else "N/A"
        cs_rows.append(
            "<tr>"
            f"<th scope=\"row\">{_esc(cs.title)} <code>({_esc(cs.criterion_id)})</code></th>"
            f"<td>{_esc(f'{cs.weight:.2f}')}</td>"
            f"<td><strong>{_esc(sc)}</strong></td>"
            f"<td>{_esc(cs.verified_count)}</td>"
            f"<td>{_esc(cs.quarantined_count)}</td>"
            f"<td>{_esc(cs.mu_count)}</td>"
            "</tr>"
        )
    sections.append(
        "<section aria-labelledby=\"sec-criteria\">"
        "<h2 id=\"sec-criteria\">Criterion Scores</h2>"
        "<div tabindex=\"0\" role=\"region\" aria-labelledby=\"sec-criteria\" class=\"table-wrapper\">"
        "<table><thead><tr>"
        "<th scope=\"col\">Criterion</th><th scope=\"col\">Weight</th>"
        "<th scope=\"col\">Score (/10)</th><th scope=\"col\">Verified</th>"
        "<th scope=\"col\">Quarantined</th><th scope=\"col\">MU</th>"
        "</tr></thead>"
        f"<tbody>{''.join(cs_rows)}</tbody></table></div></section>"
    )

    verified = [c for c in report.claims if not c.quarantined]
    finding_cards: list[str] = []
    for c in verified:
        detail = panel_lookup.get(c.claim_id)
        panel_pill = ""
        if detail is not None:
            panel_pill = (
                f"<span class=\"badge {_badge_class(detail.panel_status)}\">"
                f"{_esc(detail.panel_status.upper())}: {_esc(', '.join(detail.reviewers))}</span>"
            )
        mu_pill = (
            "<span class=\"badge badge-warn\">MU ENFORCED</span>" if c.mu_enforced else ""
        )
        ev_str = ", ".join(c.evidence_ids) if c.evidence_ids else "None"
        gaps_html = ""
        if c.missing_evidence_fields:
            gaps_html = (
                "<p class=\"meta-line\"><strong>Unresolved Gaps (MU):</strong> "
                + _esc(", ".join(c.missing_evidence_fields))
                + "</p>"
            )
        rationale_parts = [part.strip() for part in c.rationale.split(" | ") if part.strip()]
        rationale_html = "".join(f"<li>{_esc(part)}</li>" for part in rationale_parts)
        finding_cards.append(
            "<article class=\"claim-card\">"
            "<div class=\"claim-head\">"
            f"<h3><code>{_esc(c.claim_id)}</code> — {_esc(c.claim_text)}</h3>"
            "<div class=\"badges\">"
            f"<span class=\"badge {_badge_class(c.effective_verdict)}\">{_esc(c.effective_verdict)}</span>"
            f"{panel_pill}{mu_pill}"
            f"<span class=\"badge badge-neutral\">{_esc(f'{c.score:.1f}/10')} · {_esc(c.criterion_id)}</span>"
            "</div></div>"
            "<details open>"
            f"<summary>Verified Source Quote ([{_esc(c.quote_start)}:{_esc(c.quote_end)}]) &amp; Audit Rationale</summary>"
            "<div class=\"details-body\">"
            f"<blockquote>{_esc(c.source_quote)}</blockquote>"
            f"<p class=\"meta-line\"><strong>Primary Evidence IDs:</strong> <code>{_esc(ev_str)}</code></p>"
            f"<ul class=\"rationale-list\">{rationale_html}</ul>"
            f"{gaps_html}"
            "</div></details></article>"
        )
    if not finding_cards:
        finding_cards.append("<p>No verified findings passed the grounding gate.</p>")
    sections.append(
        "<section aria-labelledby=\"sec-findings\">"
        f"<h2 id=\"sec-findings\">Verified Audit Findings ({len(verified)})</h2>"
        f"{''.join(finding_cards)}</section>"
    )

    quarantined = [c for c in report.claims if c.quarantined]
    if quarantined:
        q_items = "".join(
            f"<li><code>{_esc(c.claim_id)}</code> (<code>{_esc(c.criterion_id)}</code>): "
            f"<span class=\"badge badge-bad\">{_esc(c.quarantine_reason)}</span> — "
            f"proposed <code>{_esc(c.proposed_verdict)}</code>; {_esc(c.claim_text)}</li>"
            for c in quarantined
        )
        sections.append(
            "<section aria-labelledby=\"sec-quarantined\">"
            f"<h2 id=\"sec-quarantined\">Quarantined Findings ({len(quarantined)} Blocked Pre-Score)</h2>"
            f"<details><summary>Inspect blocked / ungrounded candidate findings</summary>"
            f"<div class=\"details-body\"><ul class=\"quarantine-list\">{q_items}</ul></div></details></section>"
        )

    panel_banner = ""
    if report.panel is not None:
        pc = report.panel.counts
        panel_banner = (
            f" · Panel: <strong>{_esc(pc['consensus'])}</strong> consensus, "
            f"<strong>{_esc(pc.get('thematic_consensus', 0))}</strong> thematic, "
            f"<strong>{_esc(pc['disputed'])}</strong> disputed (MU), "
            f"<strong>{_esc(pc['unique'])}</strong> unique "
            f"({_esc(pc['reviewers_succeeded'])}/{_esc(pc['reviewers_total'])} reviewers)"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{_esc(report.rubric_title)} — syntropy-eval Audit Report</title>
<style>
:root {{
  color-scheme: light dark;
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-muted: #f1f5f9;
  --text: #0f172a;
  --muted: #475569;
  --border: #cbd5e1;
  --ok-bg: #dcfce7;
  --ok-fg: #14532d;
  --warn-bg: #fef3c7;
  --warn-fg: #78350f;
  --bad-bg: #fee2e2;
  --bad-fg: #7f1d1d;
  --mu-bg: #e0f2fe;
  --mu-fg: #0c4a6e;
  --accent: #0f766e;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1120;
    --surface: #111827;
    --surface-muted: #1e293b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --border: #334155;
    --ok-bg: #14532d;
    --ok-fg: #dcfce7;
    --warn-bg: #78350f;
    --warn-fg: #fef3c7;
    --bad-bg: #7f1d1d;
    --bad-fg: #fee2e2;
    --mu-bg: #0c4a6e;
    --mu-fg: #e0f2fe;
    --accent: #2dd4bf;
  }}
}}
@supports (color: light-dark(white, black)) {{
  :root {{
    --bg: light-dark(#f8fafc, #0b1120);
    --surface: light-dark(#ffffff, #111827);
    --surface-muted: light-dark(#f1f5f9, #1e293b);
    --text: light-dark(#0f172a, #f1f5f9);
    --muted: light-dark(#475569, #94a3b8);
    --border: light-dark(#cbd5e1, #334155);
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 2rem 1.25rem 4rem;
  font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.55;
  background: var(--bg);
  color: var(--text);
}}
main {{ max-width: 1080px; margin: 0 auto; }}
header.hero {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.25rem 1.5rem;
  margin-bottom: 1.5rem;
}}
h1 {{ margin: 0 0 0.5rem; font-size: 1.5rem; }}
h2 {{ margin: 2rem 0 0.75rem; font-size: 1.15rem; border-bottom: 1px solid var(--border); padding-bottom: 0.35rem; }}
h3 {{ margin: 0; font-size: 1rem; }}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.75rem;
  margin-top: 1rem;
}}
.kpi {{
  background: var(--surface-muted);
  border-radius: 8px;
  padding: 0.75rem 0.9rem;
}}
.kpi-label {{ font-size: 0.78rem; color: var(--muted); display: block; }}
.kpi-val {{ font-size: 1.35rem; font-weight: 700; }}
.coverage-incomplete {{
  color: var(--warn-fg);
  background: var(--warn-bg);
  border-radius: 8px;
  padding: 0.5rem 0.75rem;
  font-weight: 600;
}}
.table-wrapper {{
  overflow: auto;
  max-inline-size: 100%;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--surface);
  container-type: inline-size;
}}
table {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.92rem; }}
th, td {{ padding: 0.65rem 0.85rem; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }}
thead th {{ position: sticky; inset-block-start: 0; background: var(--surface-muted); z-index: 1; font-weight: 600; }}
tbody tr:last-child th, tbody tr:last-child td {{ border-bottom: none; }}
.claim-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1rem 1.15rem;
  margin-bottom: 1rem;
}}
.claim-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.6rem; margin-bottom: 0.65rem; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 0.4rem; align-items: center; }}
.badge {{
  display: inline-block;
  padding: 0.15rem 0.55rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  white-space: nowrap;
}}
.badge-ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
.badge-warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
.badge-bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
.badge-mu {{ background: var(--mu-bg); color: var(--mu-fg); }}
.badge-neutral {{ background: var(--surface-muted); color: var(--muted); }}
details > summary {{
  cursor: pointer;
  font-weight: 600;
  color: var(--accent);
  padding: 0.25rem 0;
}}
.details-body {{ margin-top: 0.6rem; }}
blockquote {{
  margin: 0 0 0.65rem;
  padding: 0.65rem 0.9rem;
  border-left: 3px solid var(--accent);
  background: var(--surface-muted);
  border-radius: 0 6px 6px 0;
  font-size: 0.92rem;
}}
.meta-line {{ margin: 0.35rem 0; font-size: 0.9rem; color: var(--muted); }}
.rationale-list, .quarantine-list {{ margin: 0.4rem 0 0.25rem 1.1rem; padding: 0; }}
.rationale-list li, .quarantine-list li {{ margin-bottom: 0.35rem; }}
@media (prefers-reduced-motion: no-preference) {{
  details::details-content {{ transition: opacity 0.2s ease; }}
}}
@container (width < 560px) {{
  th, td {{ padding: 0.5rem 0.6rem; font-size: 0.85rem; }}
}}
</style>
</head>
<body>
<main>
<header class="hero">
  <h1>{_esc(report.rubric_title)}</h1>
  <p class="meta-line">
    Source: <code>{_esc(report.source_name)}</code> (<code>sha256:{_esc(report.source_sha256[:12])}...</code>, {_esc(report.section_count)} sections) ·
    Rubric: <code>{_esc(report.rubric_id)}</code> v{_esc(report.rubric_version)} (<code>{_esc(report.domain)}</code>) ·
    Mode: <code>{_esc(report.mode)}</code> · Tool: <code>syntropy-eval</code> v{_esc(report.tool_version)}{panel_banner}
  </p>
  <div class="kpi-grid">
    <div class="kpi"><span class="kpi-label">Weighted Score</span><span class="kpi-val">{_esc(overall)}</span></div>
    <div class="kpi"><span class="kpi-label">Verified Claims</span><span class="kpi-val">{_esc(report.counts['verified'])} / {_esc(report.counts['total_findings'])}</span></div>
    <div class="kpi"><span class="kpi-label">Quarantined (Blocked)</span><span class="kpi-val">{_esc(report.counts['quarantined'])}</span></div>
    <div class="kpi"><span class="kpi-label">MU Unresolved</span><span class="kpi-val">{_esc(report.counts['mu_unresolved'])} ({_esc(report.counts['mu_enforced'])} enforced)</span></div>
  </div>
  {coverage_html}
</header>
{''.join(sections)}
</main>
</body>
</html>
"""


def write_report_bundle(report: EvaluationReport, out_dir: str | Path) -> dict[str, Path]:
    """Write report.json, report.md, report.html, CLAIM-MAP.md, and SHA256SUMS to out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    json_path = target / "report.json"
    md_path = target / "report.md"
    html_path = target / "report.html"
    claim_map_path = target / "CLAIM-MAP.md"
    sums_path = target / "SHA256SUMS"

    json_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    html_path.write_text(render_report_html(report), encoding="utf-8")
    claim_map_path.write_text(render_claim_map(report), encoding="utf-8")

    sum_lines = [f"{_sha256_file(target / fname)}  {fname}" for fname in ARTIFACT_FILES]
    sums_path.write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    return {
        "report_json": json_path,
        "report_md": md_path,
        "report_html": html_path,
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
