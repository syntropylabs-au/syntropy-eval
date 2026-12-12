# `syntropy-eval` v1.0 Interface Contract

This document locks the v1.0 schema, verification invariants, and CLI contract for `syntropy-eval`.

## 1. Design Invariants

1. **Deterministic Grounding Before Reporting:**
   No LLM or heuristic finding is ever written to a final report without passing through `syntropy_eval.grounding.verify_claim()`.
2. **Verbatim Source Attribution:**
   - Every accepted claim must include a `source_quote` whose normalized text matches verbatim inside the normalized ingested source document (`start_offset`, `end_offset` recorded).
   - If a finding asserts specific statistical or quantitative figures (p-values, percentages, sample sizes, currency amounts, fold changes, or multi-digit values) in its `claim_text` or `rationale`, those numbers must appear in the source text or an attached primary evidence excerpt—otherwise the finding is **quarantined** (`quarantined=True`).
3. **Explicit Epistemic Uncertainty (`MU`):**
   - Supported verdicts are strictly limited to:
     - `supported`
     - `partially_supported`
     - `contradicted`
     - `mu_unresolved`
   - Criteria with `requires_primary_evidence: true` require a matching cited primary evidence record and a non-blank verbatim `evidence_quote`. A missing or whitespace-only quote makes `evidence_verified=False`.
   - For a non-quarantined finding, `missing_evidence_fields` or missing required evidence triggers a downgrade from `supported`, `partially_supported`, or `contradicted` to `mu_unresolved` (`mu_enforced=True`).
4. **Zero-Dependency Core & Cryptographic Receipts:**
   - The core library and CLI run strictly on Python `>=3.10` standard library with offline deterministic execution (`--mode offline`).
   - Every evaluation output directory produces `report.json`, `report.md`, `report.html`, `CLAIM-MAP.md`, and `SHA256SUMS`, verifiable offline via `syntropy-eval verify-report <out_dir>`.
5. **Parallel Multi-Reviewer Panel Mode (`evaluate_panel` / `panel`):**
   - Multiple reviewer backends execute concurrently, but every reviewer's findings must pass independently through `verify_claim()` before any panel aggregation occurs.
   - Verified findings within the same criterion sharing character span overlap (`>= overlap_threshold`, default `0.35`) cluster together: matching effective verdicts merge as `consensus`, single-reviewer verified findings remain `unique`, and divergent effective verdicts across reviewers are marked `disputed` and automatically escalated to `mu_unresolved` (`mu_enforced=True`) with disagreement metadata preserved. Remaining single-reviewer findings across distinct reviewers with matching `effective_verdict` and high lexical claim/rationale overlap (`>= thematic_threshold`, default `0.28`) link into `thematic_consensus` while preserving both verified source quotes.

## 2. Rubric Schema (YAML)

Top-level required keys:
- `id`: unique slug (`[a-z0-9_-]+`)
- `version`: string (e.g., `"1.0.0"`)
- `domain`: one of `biomedical`, `journal_club`, `public_policy`, `general`
- `title`: human-readable name
- `description`: concise scope summary
- `criteria`: non-empty list of criterion objects:
  - `id`: unique criterion slug within the rubric
  - `title`: human-readable criterion name
  - `weight`: float `> 0`
  - `check_type`: one of `text_rigor`, `claim_vs_evidence`, `denominator_check`, `ethics_3rs`, `uncertainty_mu`
  - `requires_primary_evidence`: boolean (`true` / `false`)
  - `description`: what is audited
  - `guidance`: concrete evaluation rules (list of strings)

## 3. CLI Contract

```bash
syntropy-eval validate-rubric <rubric.yaml>
syntropy-eval run (--input <doc> | --pmc-id <PMCID> | --youtube-url <url> | --pdf <file.pdf>) --rubric <rubric.yaml> [--evidence <sources.json>] [--verify-trials] [--findings <findings.json>] --out-dir <dir> [--mode offline|llm] [--per-criterion | --single-shot] [--max-chars 60000]
syntropy-eval panel (--input <doc> | --pmc-id <PMCID> | --youtube-url <url> | --pdf <file.pdf>) --rubric <rubric.yaml> [--evidence <sources.json>] [--verify-trials] (--panel-config <panel.json> | --panel-findings <findings.json>) --out-dir <dir> [--per-criterion | --single-shot] [--overlap-threshold 0.35] [--max-workers N] [--max-chars 60000] [--fail-fast]
syntropy-eval verify-report <out-dir>
syntropy-eval serve [--host 127.0.0.1] [--port 8765] [--runs-dir out/workbench] [--rubrics-dir rubrics]
```

All commands exit `0` on valid verification and non-zero (`1` or `2`) on validation failure, tamper detection, or unverified report structure.

## 4. Scoring and Criterion Coverage

A criterion's score is the mean of its verified findings' scores. A criterion with zero verified findings has a `null` score. Verified findings include non-quarantined `mu_unresolved` findings. The overall score divides the weighted sum of criterion scores by the full rubric weight and rounds to two decimal places. Uncovered criteria contribute zero to the weighted sum and retain their weight in the denominator. When no positive rubric weight is covered, `overall_score` is `null`. The same rules apply to individual reviewers and the aggregated panel.

The report `counts` map includes four integer coverage fields.

- `criteria_total` is the number of criteria in the rubric.
- `criteria_covered` is the number of criteria with at least one verified finding.
- `criteria_uncovered` is the number of criteria with zero verified findings.
- `coverage_weight_pct` is the rounded percentage of total rubric weight assigned to covered criteria, or `0` when the total weight is zero.

Markdown, HTML, `CLAIM-MAP.md`, and the workbench show the covered criterion count and rubric weight percentage and flag incomplete coverage when any criterion is uncovered.
