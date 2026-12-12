# `syntropy-eval`

**Evidence-grounded rubric evaluation and `MU` claim-verification engine for biomedical science, policy analysis, and high-stakes review.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/syntropylabs-au/syntropy-eval/blob/main/notebooks/syntropy_eval_quickstart.ipynb)

Maintained by **[Andrew Sutherland, PhD](https://github.com/andrewprsutherland)** ([Syntropy Labs](https://syntropylabs.com.au)) · Licensed under **Apache-2.0**.

---

## Why `syntropy-eval`?

Generic LLM reviewers hallucinate citations, invent p-values or budget figures, and bluff confidence when underlying experimental controls or primary baselines are missing.

`syntropy-eval` enforces a deterministic verification firewall **before** any finding reaches a final score or report:

```mermaid
flowchart LR
    Doc["Source / PMC / YouTube / PDF"] --> Ingest["connectors.py + ingest.py\nSection & Timestamp Parser\n(SHA-256 Receipt)"]
    Rubric["YAML Rubric Pack"] --> Validate["rubric.py\nSchema & Check Types"]
    Ev["Primary Evidence JSON\n(Optional)"] --> Eval["evaluator.py\nOffline Fixture / Parallel LLM Judge"]
    Ingest --> Eval
    Validate --> Eval
    Eval --> Gate["grounding.py\n1. Verbatim Source Offset Check\n2. Primary Evidence Quote Check\n3. Quantitative Figure Grounding\n4. Explicit MU Downgrade Gate"]
    Gate -->|Pass| Report["report.py\nreport.json + report.md + report.html\nCLAIM-MAP.md + SHA256SUMS"]
    Gate -->|Fail| Quarantine["Quarantined Finding\n(Blocked from Score)"]
```

### Core Guarantees (See [CONTRACT.md](CONTRACT.md))
- **Verbatim Quote Offset Grounding:** Every non-quarantined claim records exact `[start:end]` character offsets in the source document (normalizing timestamps/markdown without relaxing numeric fidelity).
- **Phantom Figure Blocking:** Quantitative values cited in claims or rationales (`p = 0.008`, `42.5%`, `$833.2 billion`, `n = 8`) must exist in the source text or attached primary evidence record—fabricated figures are auto-quarantined.
- **Explicit Epistemic Uncertainty (`MU`):** Verdicts use a strict 4-state taxonomy (`supported`, `partially_supported`, `contradicted`, `mu_unresolved`). The grounding gate downgrades conclusive verdicts to `mu_unresolved` when `missing_evidence_fields` is non-empty or when required primary evidence lacks a cited record or a non-blank verbatim quote.
- **Zero Required Dependencies:** Runs cleanly on Python `>=3.10` standard library with reproducible offline verification (`./verify.sh`), standalone light/dark `report.html`, and cryptographic `CLAIM-MAP.md` + `SHA256SUMS` receipts.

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

### CLI judge backend (`v0.6.0`)

Use `--backend cli` to run an audit through a command that reads the prompt from stdin and emits findings JSON. Replace `reviewer-wrapper` with your command.

```bash
syntropy-eval run \
  --input examples/biomedical_manuscript/manuscript.md \
  --rubric rubrics/manuscript_peer_review.yaml \
  --backend cli --cli-cmd 'reviewer-wrapper --format json' \
  --out-dir out/cli_audit
```

Set `SYNTROPY_EVAL_CLI_CMD` to supply the command through the environment. The backend uses stdout or a file passed as `{output_file}` in the command arguments. Use `{model}` with `SYNTROPY_EVAL_MODEL` to pass a model name. `--cli-timeout` sets the timeout per attempt, and `--single-shot` evaluates all criteria with one prompt.

Python callers can pass `SubprocessCLIBackend(command=[...])` to `evaluate_document(..., mode="llm", judge=...)`. Panel configs accept `"provider": "cli"` reviewers alongside HTTP reviewers, with the command as a string or argument list. See [panel_cli.example.json](examples/panel_cli.example.json).

### Direct Real-World Ingestion (`v0.4.0`–`v0.5.0` Connectors)
Point `syntropy-eval` (`run` or `panel`) directly at PubMed Central open-access papers (Europe PMC XML + NCBI `efetch` XML + NCBI BioC JSON), YouTube interviews (pure-stdlib Android timedtext XML + `.vtt`/`.srt` parser), or local PDFs (`pdftotext`/`pypdf`), optionally cross-referencing NCT IDs against the ClinicalTrials.gov v2 API (`--verify-trials`), and outputting `report.html` alongside Markdown/JSON receipts:

```bash
# Audit an open-access PMC manuscript with ClinicalTrials.gov v2 registry verification
PYTHONPATH=src python3 -m syntropy_eval.cli panel \
  --pmc-id PMC7619756 \
  --verify-trials \
  --rubric rubrics/clinical_trial_consort.yaml \
  --panel-config examples/panel_gpt_gemini.example.json \
  --out-dir out/pmc7619756_consort

# Audit a live YouTube speech/interview or local PDF
PYTHONPATH=src python3 -m syntropy_eval.cli panel \
  --youtube-url "https://www.youtube.com/watch?v=rSCsONbYAlY" \
  --rubric rubrics/public_policy_receipts.yaml \
  --evidence primary_sources.json \
  --panel-config examples/panel_gpt_gemini.example.json \
  --out-dir out/youtube_audit

PYTHONPATH=src python3 -m syntropy_eval.cli run --pdf paper.pdf --rubric rubrics/journal_club_appraisal.yaml --out-dir out/pdf_audit
```

---

## Included Rubric Packs

| Rubric Pack | Domain | Highlights |
| :--- | :--- | :--- |
| [manuscript_peer_review.yaml](rubrics/manuscript_peer_review.yaml) | `biomedical` | Unmet need, vehicle/isotype controls, blinding & biological vs technical replicates, data-to-claim overreach, `MU` boundaries |
| [clinical_trial_consort.yaml](rubrics/clinical_trial_consort.yaml) | `biomedical` | Registry outcome alignment (NCT primary/secondary endpoints), sample size & power, allocation concealment, attrition/ITT, adverse-event completeness |
| [grant_proposal_rigor.yaml](rubrics/grant_proposal_rigor.yaml) | `general` | Unmet need & significance, mechanistic rationale, experimental controls & pitfalls, power/feasibility, milestone realism |
| [journal_club_appraisal.yaml](rubrics/journal_club_appraisal.yaml) | `journal_club` | Core hypothesis, key figures vs headline claims, assay weaknesses, translational realism |
| [public_policy_receipts.yaml](rubrics/public_policy_receipts.yaml) | `public_policy` | Primary-source numeric fidelity, multi-year vs annual denominator/deferral audits, technical mechanism checks, defamation-safe `MU` separation |

### Sample Verification Output (`CLAIM-MAP.md` — Biomedical & Policy Demos)
Both bundled worked examples demonstrate passing verified critiques, enforced `mu_unresolved` downgrades when power/randomization or external data are absent, and automatic quarantine of intentionally fabricated findings (`BIO-HALLUCINATION-TEST` and `POL-HALLUCINATION-TEST`):

- **Biomedical Demo (`4` verified, `1` quarantined, `1` `mu_enforced`)**: flags missing isotype/blinding controls (`BIO-01`), audits `n = 8` / `p = 0.008` reporting (`BIO-02`), catches 6-week mouse → human-cure overreach (`BIO-03`), enforces `MU` on missing randomization logs (`BIO-04`), and blocks a fabricated `99%` / `p = 0.0001` critique.
- **Public Policy Demo (`4` verified across all 4 verdict states, `1` quarantined)**: separates mechanism conflation (`POL-01`: `contradicted`), accurate `$833.2B` baseline (`POL-02`: `supported`), 4-year deferral denominator framing (`POL-03`: `partially_supported`), contested treaty trade-off (`POL-04`: `mu_unresolved`), and blocks a phantom `$450B` deficit figure.

---

## Empirical Grounding Calibration (Local vs. Frontier Judges)

Real-world per-criterion calibration across three distinct media types shows why the deterministic grounding firewall matters before any finding enters a report:

| Benchmark Case | Rubric Criteria | Judge Backend | Runtime | Verified / Quarantined | Overall Score | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| Public Policy Broadcast Transcript | `4/4` | `gemma3:12b` (local) | `304.5s` | `3 / 5` | `7.27/10` | Quarantine caught 4 unverified transcript quotes + 1 unverified evidence quote |
| Public Policy Broadcast Transcript | `4/4` | `phi4:14b` (local) | `359.7s` | `3 / 5` | `7.04/10` | Quarantine caught 5 unverified transcript quotes; 1 `MU` downgrade enforced |
| Public Policy Broadcast Transcript | `4/4` | Frontier GPT-class | `52.4s` | `8 / 0` | `4.25/10` | 100% verbatim grounding (`sup=2`, `part=1`, `contra=1`, `mu=4`) |
| Biomedical Manuscript (`PMC13850278`) | `5/5` | `gemma3:12b` (local) | `297.2s` | `7 / 3` | `8.00/10` | Quarantine blocked fabricated line-number citations (`34`, `45,52`) |
| Biomedical Manuscript (`PMC13850278`) | `5/5` | `phi4:14b` (local) | `342.7s` | `9 / 1` | `7.44/10` | Strong manuscript recall; caught missing controls & blinded checks (`mu=7`, `3` enforced) |
| Biomedical Manuscript (`PMC13850278`) | `5/5` | Frontier GPT-class | `59.6s` | `8 / 0` | `4.61/10` | 100% verbatim grounding; flagged missing sample-size power, blinding & DeLong validation (`mu=7`) |
| Public Policy Platform Statement | `4/4` | Frontier GPT-class | `61.7s` | `7 / 0` | `4.53/10` | 100% verbatim grounding; separated all uncosted pre-legislation targets into `mu_unresolved` (`7/7`) |

In `v0.2.0`–`v0.4.0`, LLM mode defaults to parallel per-criterion prompting (`--per-criterion`, `criterion_workers=4`, opt-out via `--single-shot`), strips `<think>` reasoning blocks, retries transient HTTP failures, normalizes European middle-dot decimals (`0·05` → `0.05`), and grounds attached evidence `published_at` dates behind `syntropy_eval.grounding`.

---

## Parallel Multi-Reviewer Panel Mode (`v0.3.0`)

Single-model reviews can overlook subtle statistical omissions or disagree on severity. `syntropy-eval panel` runs multiple frontier or local `JudgeBackend` instances concurrently via Python stdlib `ThreadPoolExecutor`, passes every reviewer independently through `verify_claim()` **before** aggregation (tracking per-reviewer `prompt_tokens` / `completion_tokens` telemetry), and clusters verified findings via two-tier span overlap and lexical Jaccard similarity:

- **`consensus`:** Multiple grounded reviewers agree on verdict for the same claim span (weighted average score preserved).
- **`thematic_consensus`:** Multiple grounded reviewers independently raise the same underlying critique on adjacent or non-overlapping evidence quotes (`Jaccard >= 0.28`), deduplicated into a single thematic consensus entry.
- **`disputed` → Auto-`MU`:** Grounded reviewers diverge on verdict — automatically escalated to `mu_unresolved` (`mu_enforced=True`) with both rationales preserved side by side for human review.
- **`unique`:** A verified omission or contradiction spotted by only one reviewer is preserved with explicit model attribution.

```bash
# Offline multi-reviewer demo (verifies consensus, dispute->MU, unique, and quarantine)
PYTHONPATH=src python3 -m syntropy_eval.cli panel \
  --input examples/biomedical_manuscript/manuscript.md \
  --rubric rubrics/manuscript_peer_review.yaml \
  --panel-findings examples/biomedical_manuscript/panel_findings_demo.json \
  --out-dir out/panel_demo

# Live parallel frontier panel (OpenAI + Gemini OpenAI-compatible endpoint)
export OPENAI_API_KEY=... GEMINI_API_KEY=...
PYTHONPATH=src python3 -m syntropy_eval.cli panel \
  --pmc-id PMC7619756 \
  --rubric rubrics/manuscript_peer_review.yaml \
  --panel-config examples/panel_gpt_gemini.example.json \
  --out-dir out/panel_live
```

Every panel run also writes a **Per-Criterion Cross-Model Alignment** matrix and a self-contained single-file `report.html` (adaptive light/dark theme, zero external JS/CSS dependencies) covered by `SHA256SUMS`.

### Discriminative Calibration & Speedup (`v0.4.0`: Frontier GPT-Class + `gemini-4-neon`)

With parallel per-criterion execution (`criterion_workers=4`), primary `published_at` grounding, and European middle-dot decimal normalization (`·`), live panels finish in **~`56–78s`** (`3.1×` faster on broadcast transcripts with **`0` quarantined**) and clearly separate rigorous trial design from spun or under-powered studies:

| Benchmark Case | Parallel Wall Clock | Per-Reviewer Runtimes & Scores | Verified / Quarantined | Panel Outcome | Panel Score |
| :--- | :---: | :--- | :---: | :--- | :---: |
| Double-Blind RCT + Registry Audit (`PMC7619756` + `--verify-trials` `NCT03475342`, CONSORT) | `63.8s` | Frontier GPT-class `63.75s` (`8.10`), `gemini-4-neon` `59.10s` (`8.66`, `54,378` tokens) | `11 / 0` | **`8` consensus**, `1` disputed (`MU`), `2` unique; `5/5` CONSORT aligned | **`8.39/10`** |
| High-Rigor Double-Blind RCT (`PMC7619756`, n=15,068) | `77.7s` | Frontier GPT-class `65.91s` (`6.72`), `gemini-4-neon` `77.72s` (`7.12`) | `16 / 0` | **`3` consensus**, `1` disputed (`MU`), `12` unique (`sup=7`, `contra=0`) | **`7.15/10`** |
| Under-Enrolled RCT w/ Discussion Spin (`PMC13161528`, n=39) | `73.8s` | Frontier GPT-class `62.29s` (`5.11`), `gemini-4-neon` `73.84s` (`4.33`) | `15 / 0` | **`3` consensus**, `2` disputed (`MU`), `10` unique (`contra=2`) | **`4.58/10`** |
| Observational Biomarker Study (`PMC13850278`, n=480) | `120.3s` | Frontier GPT-class `63.24s` (`4.22`), `gemini-4-neon` `120.25s` (`4.44`) | `14 / 0` | **`5` consensus**, `0` disputed, `9` unique (`mu=14`) | **`4.44/10`** |
| Direct YouTube Broadcast Transcript (`rSCsONbYAlY`) | `55.9s` (`0.7s` fetch) | Frontier GPT-class `52.69s` (`4.38`), `gemini-4-neon` `55.89s` (`5.30`) | `12 / 0` | **`2` consensus**, `2` disputed (`MU`), `8` unique (`contra=2`) | **`4.39/10`** |
| Public Policy Platform Statement (`v0.3.0`) | `112.1s` | Frontier GPT-class `60.00s` (`6.09`), `gemini-4-neon` `112.10s` (`4.69`) | `10 / 0` | **`6` consensus**, `0` disputed, `4` unique (`mu=9`) | **`5.52/10`** |

---

## Verified 9-Case Calibration Benchmark (v0.6.0 CLI Panel)

The local-only `"provider": "cli"` panel used `SubprocessCLIBackend` with `gpt-6.2-sol` and `gpt-6.2-astra` at `reasoning_effort="low"`. The PMC CONSORT trials ran with `per_criterion=True` and `criterion_workers=3`. The Victorian policy receipts ran with `--single-shot`.

Grounding was `100.0%` across `162/162` individual reviewer claims and `102/102` clustered panel claims, with `0` quarantined. All `9/9` bundles passed the `verify-report` SHA-256 and `CLAIM-MAP.md` integrity checks.

| Case | Rubric | Primary Evidence | Score | `gpt-6.2-sol` (Ver/Quar, Score, Time) | `gpt-6.2-astra` (Ver/Quar, Score, Time) | Grounding | Panel Clusters (`Cons / Them / Disp / Uniq`) | `MU` (`Unres / Enf`) | `verify-report` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PMC7619756` | `clinical_trial_consort` | `NCT03475342`, `NCT06519422` | `7.99/10` | `10/0`, `7.65`, `28.65s` | `10/0`, `8.53`, `28.08s` | `100.0%` | `6 / 0 / 3 / 2` | `7 / 3` | PASS |
| `PMC12266845` | `clinical_trial_consort` | `NCT04658498`, `NCT04347317`, `NCT03758573`, `NCT03240263` | `3.04/10` | `10/0`, `3.77`, `26.72s` | `10/0`, `1.98`, `27.13s` | `100.0%` | `3 / 0 / 1 / 12` | `13 / 1` | PASS |
| `PMC11091610` | `clinical_trial_consort` | `NCT05822908`, `NCT05111249`, `NCT04120493`, `NCT05243017`, `NCT05358717` | `4.17/10` | `10/0`, `4.38`, `27.97s` | `10/0`, `3.98`, `29.73s` | `100.0%` | `7 / 1 / 2 / 0` | `9 / 2` | PASS |
| `PMC13001372` | `clinical_trial_consort` | `NCT06303752` | `5.68/10` | `10/0`, `5.33`, `28.58s` | `10/0`, `5.83`, `28.29s` | `100.0%` | `4 / 2 / 1 / 6` | `11 / 1` | PASS |
| `PMC12538144` | `clinical_trial_consort` | `NCT03900429`, `NCT05500222`, `NCT04173065`, `NCT03008070`, `NCT04849728` | `4.63/10` | `10/0`, `4.60`, `29.01s` | `10/0`, `4.62`, `32.80s` | `100.0%` | `7 / 1 / 1 / 2` | `10 / 4` | PASS |
| `PMC10178968` | `clinical_trial_consort` | `NCT03223376`, `NCT04660760`, `NCT04342910`, `NCT03889626`, `NCT04879368` | `2.94/10` | `10/0`, `3.10`, `27.77s` | `10/0`, `2.77`, `29.98s` | `100.0%` | `6 / 0 / 0 / 8` | `12 / 1` | PASS |
| `PMC11235274` | `clinical_trial_consort` | `NCT02953678`, `NCT02913261`, `NCT03774082`, `NCT02997280`, `NCT03491215` | `2.59/10` | `10/0`, `2.58`, `32.06s` | `10/0`, `2.58`, `33.06s` | `100.0%` | `5 / 1 / 1 / 6` | `12 / 3` | PASS |
| `vic_budget_2026_27` | `public_policy_receipts` | `EV-DTF-2026-01`, `EV-PBO-2026-02` | `6.60/10` | `7/0`, `5.88`, `37.82s` | `5/0`, `8.34`, `30.50s` | `100.0%` | `3 / 0 / 0 / 6` | `5 / 0` | PASS |
| `vic_economy_housing_2026` | `public_policy_receipts` | `EV-ABS-LAB-2026-10`, `EV-ABS-BLD-2026-10`, `EV-VAGO-AFR-2026` | `3.81/10` | `5/0`, `4.50`, `28.22s` | `5/0`, `3.12`, `27.85s` | `100.0%` | `5 / 0 / 0 / 0` | `3 / 1` | PASS |

- `SubprocessCLIBackend` returned 162 reviewer claims that passed grounding with zero quarantines.
- Across the seven CONSORT RCTs, the two reviewers' scores differed by an average of `0.56/10`.
- Disputed clusters surfaced ambiguities about protocol and registry amendments through `MU_ENFORCED`.
- Both Victorian policy cases passed receipt verification, with `5/5` consensus clusters on `vic_economy_housing_2026`.

---

## Local Browser Workbench (`syntropy-eval serve`)

Launch the zero-dependency local web UI backed by Python's stdlib `ThreadingHTTPServer`:

```bash
PYTHONPATH=src python3 -m syntropy_eval.cli serve --port 8765
```

- Exposes `/api/meta` (available rubrics and backend status without exposing environment secrets), `/api/audit` (runs single-model or panel audits across PMC IDs, YouTube URLs, or pasted text with optional `--verify-trials`), and path-traversal-guarded `/runs/<run-id>/report.html` outputs.
- In `v0.6.0`, the workbench validates loopback hosts and POST origins, checks audit JSON requests, and caps body read time and concurrent audits. It reserves a unique directory for each run and discovers all five bundled rubrics in wheel installs. Custom endpoints use `SYNTROPY_EVAL_BASE_URL` and `SYNTROPY_EVAL_MODEL` when request values are omitted.

---

## Extensibility

Any domain workflow that evaluates structured documents against explicit criteria (e.g., grant review, ethics/biosafety pre-checks, clinical trial appraisal, or policy audits) can be added as a standalone YAML rubric pack conforming to [CONTRACT.md](CONTRACT.md) without modifying core engine code.
