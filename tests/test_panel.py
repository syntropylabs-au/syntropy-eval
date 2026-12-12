"""Unit and CLI integration tests for parallel multi-reviewer panel mode."""

from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from syntropy_eval.cli import main
from syntropy_eval.ingest import ingest_text
from syntropy_eval.models import RawClaimFinding
from syntropy_eval.panel import (
    FixtureJudge,
    ReviewerSpec,
    evaluate_panel,
    load_panel_config,
    make_cli_reviewer,
    make_openai_compatible_reviewer,
)
from syntropy_eval.rubric import load_rubric

ROOT = Path(__file__).resolve().parent.parent


class _SlowJudge:
    def __init__(self, findings: list[RawClaimFinding], delay_s: float) -> None:
        self._findings = findings
        self._delay_s = delay_s
        self.thread_name: str | None = None

    def propose_findings(self, document, rubric, evidence):
        self.thread_name = threading.current_thread().name
        time.sleep(self._delay_s)
        return list(self._findings)


class _FailingJudge:
    def propose_findings(self, document, rubric, evidence):
        raise RuntimeError("simulated upstream 503")


class PanelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rubric = load_rubric(ROOT / "rubrics/manuscript_peer_review.yaml")
        self.doc = ingest_text(
            "No isotype IgG control arm was included in this study, and blinding was omitted.\n"
            "Treatment increased insulitis-free islets from 31% to 62% across 6 weeks (p = 0.008).\n"
            "Statistical power justification and animal randomization logs were omitted.\n",
            source_name="manuscript.md",
        )

    def test_parallel_execution_runs_reviewers_concurrently(self) -> None:
        finding = RawClaimFinding(
            criterion_id="experimental_design_controls",
            claim_id="C01",
            claim_text="Methods omit isotype control and blinding.",
            source_quote="No isotype IgG control arm was included in this study, and blinding was omitted.",
            proposed_verdict="supported",
            rationale="Explicitly missing isotype control and blinding.",
            score=5.0,
        )
        j1 = _SlowJudge([finding], delay_s=0.15)
        j2 = _SlowJudge([finding], delay_s=0.15)

        t0 = time.monotonic()
        report = evaluate_panel(
            self.doc,
            self.rubric,
            [
                ReviewerSpec("r1", j1, model="m1", provider="openai"),
                ReviewerSpec("r2", j2, model="m2", provider="gemini"),
            ],
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.27)
        self.assertIsNotNone(report.panel)
        assert report.panel is not None
        self.assertEqual(report.panel.counts["consensus"], 1)
        self.assertEqual(report.counts["verified"], 1)
        self.assertEqual(report.overall_score, 1.11)
        self.assertEqual(report.counts["criteria_total"], 5)
        self.assertEqual(report.counts["criteria_covered"], 1)
        self.assertEqual(report.counts["criteria_uncovered"], 4)
        self.assertEqual(report.counts["coverage_weight_pct"], 22)
        self.assertEqual([reviewer.overall_score for reviewer in report.panel.reviewers], [1.11, 1.11])

    def test_disputed_verdicts_escalate_to_mu_and_block_hallucination_before_merge(self) -> None:
        r1_findings = [
            RawClaimFinding(
                criterion_id="claim_to_data_alignment",
                claim_id="A1",
                claim_text="Authors overstate preclinical findings.",
                source_quote="Treatment increased insulitis-free islets from 31% to 62% across 6 weeks (p = 0.008).",
                proposed_verdict="contradicted",
                rationale="Measured only 6 weeks of mouse islets (31% to 62%).",
                score=2.0,
            ),
            RawClaimFinding(
                criterion_id="replicates_statistical_rigor",
                claim_id="A2",
                claim_text="Statistical power justification was omitted.",
                source_quote="Statistical power justification and animal randomization logs were omitted.",
                proposed_verdict="supported",
                rationale="Power calculation missing.",
                score=4.0,
            ),
        ]
        r2_findings = [
            RawClaimFinding(
                criterion_id="claim_to_data_alignment",
                claim_id="B1",
                claim_text="Effect size is real but scope is narrow.",
                source_quote="Treatment increased insulitis-free islets from 31% to 62% across 6 weeks (p = 0.008).",
                proposed_verdict="partially_supported",
                rationale="Shows 31% to 62% increase (p = 0.008), partially supporting efficacy.",
                score=6.0,
            ),
            RawClaimFinding(
                criterion_id="replicates_statistical_rigor",
                claim_id="B-HALLUC",
                claim_text="Fabricated p = 0.0001 across 999 patients.",
                source_quote="Nonexistent sentence from nowhere at all.",
                proposed_verdict="supported",
                rationale="Hallucinated claim.",
                score=9.0,
            ),
        ]

        report = evaluate_panel(
            self.doc,
            self.rubric,
            [
                ReviewerSpec("gpt", FixtureJudge(r1_findings), model="gpt-4.1", provider="openai"),
                ReviewerSpec("gemini", FixtureJudge(r2_findings), model="gemini-2.5-flash", provider="gemini"),
            ],
        )
        assert report.panel is not None
        self.assertEqual(report.panel.counts["disputed"], 1)
        self.assertEqual(report.panel.counts["unique"], 1)
        self.assertEqual(report.counts["quarantined"], 1)
        self.assertEqual(report.counts["verified"], 2)

        by_crit = {c.criterion_id: c for c in report.claims if not c.quarantined}
        disputed = by_crit["claim_to_data_alignment"]
        self.assertEqual(disputed.effective_verdict, "mu_unresolved")
        self.assertTrue(disputed.mu_enforced)
        self.assertTrue(any(m.startswith("panel_verdict_disagreement:") for m in disputed.missing_evidence_fields))
        self.assertAlmostEqual(disputed.score, 4.0)

        unique = by_crit["replicates_statistical_rigor"]
        self.assertEqual(unique.effective_verdict, "supported")
        self.assertIn("[gpt]", unique.rationale)

        quarantined = [c for c in report.claims if c.quarantined]
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].claim_id, "Q-gemini-B-HALLUC")

    def test_partial_reviewer_failure_continues_unless_fail_fast(self) -> None:
        valid_finding = RawClaimFinding(
            criterion_id="experimental_design_controls",
            claim_id="OK1",
            claim_text="Missing control arm.",
            source_quote="No isotype IgG control arm was included in this study, and blinding was omitted.",
            proposed_verdict="supported",
            rationale="Omission verified.",
            score=5.0,
        )
        report = evaluate_panel(
            self.doc,
            self.rubric,
            [
                ReviewerSpec("ok_rev", FixtureJudge([valid_finding]), model="m1", provider="openai"),
                ReviewerSpec("broken_rev", _FailingJudge(), model="m2", provider="gemini"),
            ],
        )
        assert report.panel is not None
        self.assertEqual(report.panel.counts["reviewers_succeeded"], 1)
        self.assertEqual(report.panel.counts["reviewers_failed"], 1)
        self.assertEqual(report.panel.reviewers[1].status, "error")
        self.assertIn("RuntimeError", report.panel.reviewers[1].error or "")

        with self.assertRaises(RuntimeError):
            evaluate_panel(
                self.doc,
                self.rubric,
                [
                    ReviewerSpec("ok_rev", FixtureJudge([valid_finding])),
                    ReviewerSpec("broken_rev", _FailingJudge()),
                ],
                fail_fast=True,
            )

        with self.assertRaises(RuntimeError):
            evaluate_panel(
                self.doc,
                self.rubric,
                [ReviewerSpec("broken_rev", _FailingJudge())],
            )

    def test_provider_presets_and_panel_config_loader(self) -> None:
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-openai", "GEMINI_API_KEY": "test-gemini"},
            clear=False,
        ):
            r_openai = make_openai_compatible_reviewer("gpt", provider="openai")
            r_gemini = make_openai_compatible_reviewer("gem", provider="gemini")
            self.assertEqual(r_openai.judge.base_url, "https://api.openai.com/v1")  # type: ignore[attr-defined]
            self.assertEqual(
                r_gemini.judge.base_url,  # type: ignore[attr-defined]
                "https://generativelanguage.googleapis.com/v1beta/openai",
            )
            self.assertEqual(r_gemini.judge.api_key, "test-gemini")  # type: ignore[attr-defined]

            loaded = load_panel_config(ROOT / "examples/panel_gpt_gemini.example.json")
            self.assertEqual([s.name for s in loaded], ["gpt", "gemini"])

    def test_custom_provider_uses_explicit_or_environment_configuration(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SYNTROPY_EVAL_API_KEY": "test-key",
                "SYNTROPY_EVAL_BASE_URL": "https://reviewer.example/v1",
                "SYNTROPY_EVAL_MODEL": "env-model",
            },
            clear=True,
        ):
            configured = make_openai_compatible_reviewer("custom", provider="custom")
            self.assertEqual(configured.judge.base_url, "https://reviewer.example/v1")
            self.assertEqual(configured.model, "env-model")
            explicit = make_openai_compatible_reviewer(
                "custom", provider="custom", base_url="https://override.example/v1", model="explicit-model"
            )
            self.assertEqual(explicit.judge.base_url, "https://override.example/v1")
            self.assertEqual(explicit.model, "explicit-model")
            openai = make_openai_compatible_reviewer("openai", provider="openai")
            self.assertEqual(openai.judge.base_url, "https://api.openai.com/v1")
            self.assertEqual(openai.model, "gpt-4.1")

        with patch.dict(os.environ, {"SYNTROPY_EVAL_API_KEY": "test-key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "Custom reviewer requires a base_url"):
                make_openai_compatible_reviewer("custom", provider="custom")

    def test_cli_panel_offline_end_to_end_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "panel_out"
            rc = main(
                [
                    "panel",
                    "--input",
                    str(ROOT / "examples/biomedical_manuscript/manuscript.md"),
                    "--rubric",
                    str(ROOT / "rubrics/manuscript_peer_review.yaml"),
                    "--panel-findings",
                    str(ROOT / "examples/biomedical_manuscript/panel_findings_demo.json"),
                    "--out-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(main(["verify-report", str(out_dir)]), 0)

            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "panel-offline")
            self.assertEqual(report["panel"]["counts"]["consensus"], 1)
            self.assertEqual(report["panel"]["counts"]["disputed"], 1)
            self.assertEqual(report["panel"]["counts"]["unique"], 2)
            self.assertEqual(report["counts"]["verified"], 4)
            self.assertEqual(report["counts"]["quarantined"], 1)
            self.assertGreaterEqual(report["counts"]["mu_enforced"], 2)

            report_md = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("Reviewer Panel Summary", report_md)
            self.assertIn("Per-Criterion Cross-Model Alignment", report_md)
            self.assertIn("[DISPUTED -> MU:", report_md)

            comps = {c["criterion_id"]: c for c in report["panel"]["criterion_comparisons"]}
            self.assertEqual(comps["experimental_design_controls"]["agreement"], "aligned")
            self.assertAlmostEqual(comps["experimental_design_controls"]["score_spread"], 0.5)
            self.assertEqual(comps["claim_to_data_alignment"]["agreement"], "mixed")

            report_html = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn('<meta name="color-scheme" content="light dark">', report_html)
            self.assertIn("CONSENSUS:", report_html)
            self.assertIn("DISPUTED:", report_html)

            (out_dir / "report.html").write_text("<html>tampered</html>\n", encoding="utf-8")
            self.assertEqual(main(["verify-report", str(out_dir)]), 1)

            (out_dir / "CLAIM-MAP.md").write_text("tampered\n", encoding="utf-8")
            self.assertEqual(main(["verify-report", str(out_dir)]), 1)

    def test_panel_config_runs_local_cli_reviewers(self) -> None:
        quote = "No isotype IgG control arm was included in this study, and blinding was omitted."
        findings = [
            {
                "criterion_id": "experimental_design_controls",
                "claim_id": "C01",
                "claim_text": "Methods omit isotype control and blinding.",
                "source_quote": quote,
                "proposed_verdict": "supported",
                "rationale": "The document explicitly describes both omissions.",
                "score": 9.0,
            }
        ]
        script = (
            "import json, os, pathlib, sys\n"
            "assert pathlib.Path('manuscript.md').is_file()\n"
            "assert os.environ['REVIEWER_TEST_MODE'] == 'offline'\n"
            "assert sys.stdin.read().strip()\n"
            f"print(json.dumps({{'findings': {findings!r}}}))\n"
        )
        command = [sys.executable, "-c", script]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "manuscript.md"
            source.write_text(quote, encoding="utf-8")
            options = {
                "timeout_seconds": 10,
                "per_criterion": False,
                "criterion_workers": 1,
                "cwd": str(folder),
                "env": {"REVIEWER_TEST_MODE": "offline"},
            }
            config = folder / "panel.json"
            config.write_text(
                json.dumps(
                    {
                        "reviewers": [
                            dict(options, name="first", provider="cli", command=command, model="test-model"),
                            dict(options, name="second", backend="cli", command=shlex.join(command)),
                        ]
                    }
                ),
                encoding="utf-8",
            )
            reviewers = load_panel_config(config)
            self.assertEqual([spec.provider for spec in reviewers], ["cli", "cli"])
            self.assertEqual(reviewers[0].model, "test-model")
            with self.assertRaisesRegex(ValueError, "name must be non-empty"):
                make_cli_reviewer(" ", command=command)

            out_dir = folder / "report"
            self.assertEqual(
                main(
                    [
                        "panel",
                        "--input",
                        str(source),
                        "--rubric",
                        str(ROOT / "rubrics/manuscript_peer_review.yaml"),
                        "--panel-config",
                        str(config),
                        "--out-dir",
                        str(out_dir),
                    ]
                ),
                0,
            )
            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["panel"]["counts"]["consensus"], 1)
            self.assertEqual([r["status"] for r in report["panel"]["reviewers"]], ["ok", "ok"])

    def test_report_html_escapes_script_payloads(self) -> None:
        from syntropy_eval.report import render_report_html

        xss_finding = RawClaimFinding(
            criterion_id="experimental_design_controls",
            claim_id="XSS-01",
            claim_text='<script>alert("xss")</script>',
            source_quote="No isotype IgG control arm was included in this study, and blinding was omitted.",
            proposed_verdict="supported",
            rationale="Quoted check with <b>tag</b>.",
            score=6.0,
        )
        rep = evaluate_panel(
            self.doc,
            self.rubric,
            [ReviewerSpec("r1", FixtureJudge([xss_finding]), model="m1", provider="custom")],
        )
        html_doc = render_report_html(rep)
        self.assertNotIn("<script>alert", html_doc)
        self.assertIn("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;", html_doc)

    def test_thematic_consensus_and_token_telemetry_propagation(self) -> None:
        doc = ingest_text(
            "Section 1: Treatment packs were identically labeled and concealed by an independent statistician.\n"
            "Section 2: Random allocation used numbered envelopes so investigators remained masked throughout outcome assessment.\n"
            "Section 3: Baseline age differed marginally across arms.\n",
            source_name="rct.md",
        )

        class _UsageJudge(FixtureJudge):
            def __init__(self, findings: list[RawClaimFinding], p_tok: int, c_tok: int) -> None:
                super().__init__(findings)
                self.last_usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}

        r1 = [
            RawClaimFinding(
                criterion_id="experimental_design_controls",
                claim_id="A1",
                claim_text="Independent allocation concealment and masked outcome assessment.",
                source_quote="Section 1: Treatment packs were identically labeled and concealed by an independent statistician.",
                proposed_verdict="supported",
                rationale="Independent allocation concealment and identical pack masking maintained throughout.",
                score=9.0,
            )
        ]
        r2 = [
            RawClaimFinding(
                criterion_id="experimental_design_controls",
                claim_id="B1",
                claim_text="Allocation concealment and investigator masking prevented assessment bias.",
                source_quote="Section 2: Random allocation used numbered envelopes so investigators remained masked throughout outcome assessment.",
                proposed_verdict="supported",
                rationale="Numbered envelopes ensured allocation concealment and masked outcome assessment throughout.",
                score=8.5,
            )
        ]

        rep = evaluate_panel(
            doc,
            self.rubric,
            [
                ReviewerSpec("gpt", _UsageJudge(r1, 1200, 350), model="gpt-6.1-sol", provider="openai"),
                ReviewerSpec("gemini", _UsageJudge(r2, 1100, 400), model="gemini-4-neon", provider="gemini"),
            ],
        )
        assert rep.panel is not None
        self.assertEqual(rep.panel.counts["thematic_consensus"], 1)
        self.assertEqual(rep.counts["verified"], 1)
        self.assertEqual(rep.panel.reviewers[0].prompt_tokens, 1200)
        self.assertEqual(rep.panel.reviewers[1].completion_tokens, 400)
        from syntropy_eval.report import render_report_html, render_report_markdown

        md = render_report_markdown(rep)
        html_doc = render_report_html(rep)
        self.assertIn("[THEMATIC CONSENSUS: gpt, gemini]", md)
        self.assertIn("1200+350", md)
        self.assertIn("THEMATIC_CONSENSUS: gpt, gemini", html_doc)

    def test_thematic_consensus_includes_three_distinct_reviewers(self) -> None:
        quotes = [
            "Identical treatment packs were labeled by the statistician.",
            "Investigators remained masked throughout outcome assessment.",
            "Randomized allocations were stored in numbered envelopes.",
            "Treatment assignments remained confidential during data entry.",
        ]
        doc = ingest_text("\n".join(quotes), source_name="rct.md")
        findings = [
            RawClaimFinding(
                criterion_id="experimental_design_controls",
                claim_id=f"C{idx}",
                claim_text="Independent allocation concealment and masked outcome assessment.",
                source_quote=quote,
                proposed_verdict="supported",
                rationale="Independent allocation concealment maintained investigator masking.",
                score=9.0,
            )
            for idx, quote in enumerate(quotes)
        ]
        report = evaluate_panel(
            doc,
            self.rubric,
            [
                ReviewerSpec("first", FixtureJudge([findings[0], findings[3]])),
                ReviewerSpec("second", FixtureJudge([findings[1]])),
                ReviewerSpec("third", FixtureJudge([findings[2]])),
            ],
        )
        assert report.panel is not None
        self.assertEqual(report.panel.counts["thematic_consensus"], 1)
        self.assertEqual(report.panel.counts["unique"], 1)
        self.assertEqual(report.panel.panel_claims[0].reviewers, ("first", "second", "third"))


if __name__ == "__main__":
    unittest.main()
