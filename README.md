# `syntropy-eval`

**Open-core, evidence-grounded rubric evaluation and `MU` claim-verification engine for biomedical science, policy analysis, and high-stakes review.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syntropylabs-au/syntropy-eval/blob/main/notebooks/syntropy_eval_quickstart.ipynb)

Developed by **[Syntropy Labs](https://syntropylabs.com.au)** ([Andrew Sutherland, PhD](https://github.com/andrewprsutherland)) · Licensed under **Apache-2.0**.

---

## Why `syntropy-eval`?

Generic LLM reviewers hallucinate citations, invent p-values or budget figures, and bluff confidence when underlying experimental controls or primary baselines are missing.

`syntropy-eval` enforces a deterministic verification firewall **before** any finding reaches a final score or report:

```mermaid
flowchart LR
    Doc["Source Document / Transcript"] --> Ingest["ingest.py\nSection + Timestamp Parser\n(SHA-256 Receipt)"]
    Rubric["YAML Rubric Pack"] --> Validate["rubric.py\nSchema & Check Types"]
    Ev["Primary Evidence JSON\n(Optional)"] --> Eval["evaluator.py\nOffline Fixture / LLM Judge"]
    Ingest --> Eval
    Validate --> Eval
    Eval --> Gate["grounding.py\n1. Verbatim Source Offset Check\n2. Primary Evidence Quote Check\n3. Quantitative Figure Grounding\n4. Explicit MU Downgrade Gate"]
    Gate -->|Pass| Report["report.py\nreport.json + report.md\nCLAIM-MAP.md + SHA256SUMS"]
    Gate -->|Fail| Quarantine["Quarantined Finding\n(Blocked from Score)"]
```

### Core Guarantees (See [CONTRACT.md](CONTRACT.md))
- **Verbatim Quote Offset Grounding:** Every non-quarantined claim records exact `[start:end]` character offsets in the source document (normalizing timestamps/markdown without relaxing numeric fidelity).
- **Phantom Figure Blocking:** Quantitative values cited in rationales (`p = 0.008`, `42.5%`, `$833.2 billion`, `n = 8`) must exist in the source text, primary evidence record, or quoted claim—fabricated figures are auto-quarantined.
- **Explicit Epistemic Uncertainty (`MU`):** Verdicts use a strict 4-state taxonomy (`supported`, `partially_supported`, `contradicted`, `mu_unresolved`). When `missing_evidence_fields` are present or `requires_primary_evidence: true` has no attached primary record, conclusive verdicts are automatically downgraded to `mu_unresolved`.
- **Zero Required Dependencies:** Runs cleanly on Python `>=3.10` standard library with reproducible offline verification (`./verify.sh`) and cryptographic `CLAIM-MAP.md` + `SHA256SUMS` receipts.

---

## Quickstart (3 Commands)

```bash
git clone https://github.com/syntropylabs-au/syntropy-eval.git
cd syntropy-eval
./verify.sh
```

Or run an individual audit directly from source or after `pip install -e .`:

```bash
PYTHONPATH=src python3 -m syntropy_eval.cli run \
  --input examples/biomedical_manuscript/manuscript.md \
  --rubric rubrics/manuscript_peer_review.yaml \
  --findings examples/biomedical_manuscript/findings_demo.json \
  --out-dir out/biomedical \
  --mode offline

PYTHONPATH=src python3 -m syntropy_eval.cli verify-report out/biomedical
```

---

## Included Open-Core Rubric Packs

| Rubric Pack | Domain | Highlights |
| :--- | :--- | :--- |
| [manuscript_peer_review.yaml](rubrics/manuscript_peer_review.yaml) | `biomedical` | Unmet need, vehicle/isotype controls, blinding & biological vs technical replicates, data-to-claim overreach, `MU` boundaries |
| [journal_club_appraisal.yaml](rubrics/journal_club_appraisal.yaml) | `journal_club` | Core hypothesis, key figures vs headline claims, assay weaknesses, translational realism |
| [public_policy_receipts.yaml](rubrics/public_policy_receipts.yaml) | `public_policy` | Primary-source numeric fidelity, multi-year vs annual denominator/deferral audits, technical mechanism checks, defamation-safe `MU` separation |

### Sample Verification Output (`CLAIM-MAP.md` — Biomedical & Policy Demos)
Both bundled worked examples demonstrate passing verified critiques, enforced `mu_unresolved` downgrades when power/randomization or external data are absent, and automatic quarantine of intentionally fabricated findings (`BIO-HALLUCINATION-TEST` and `POL-HALLUCINATION-TEST`):

- **Biomedical Demo (`4` verified, `1` quarantined, `1` `mu_enforced`)**: flags missing isotype/blinding controls (`BIO-01`), audits `n = 8` / `p = 0.008` reporting (`BIO-02`), catches 6-week mouse → human-cure overreach (`BIO-03`), enforces `MU` on missing randomization logs (`BIO-04`), and blocks a fabricated `99%` / `p = 0.0001` critique.
- **Public Policy Demo (`4` verified across all 4 verdict states, `1` quarantined)**: separates mechanism conflation (`POL-01`: `contradicted`), accurate `$833.2B` baseline (`POL-02`: `supported`), 4-year deferral denominator framing (`POL-03`: `partially_supported`), contested treaty trade-off (`POL-04`: `mu_unresolved`), and blocks a phantom `$450B` deficit figure.

---

## Open-Core Architecture Boundary

`syntropy-eval` publishes the deterministic grounding engine, rubric validator, `CLAIM-MAP` receipt generator, and starter open-core rubrics under `Apache-2.0`. Institutional compliance packs (e.g., NHMRC/NIH grant review, Australian AEC 3Rs ethics, OGTR/IBC biosafety), live literature/government connectors, and private hosted zero-retention workflows live separately in Syntropy Labs' private commercial stack.
