"""End-to-end CLI and report bundle verification tests."""

from __future__ import annotations

import json
import os
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from syntropy_eval.cli import main

ROOT = Path(__file__).resolve().parent.parent


class EndToEndTests(unittest.TestCase):
    def test_run_cli_backend_without_llm_mode(self) -> None:
        script = """
import json
import sys

data = json.loads(sys.stdin.read().splitlines()[-1])
criterion = data["rubric"]["criteria"][0]
print(json.dumps({"findings": [{
    "criterion_id": criterion["id"],
    "claim_id": "CLI-CLAIM",
    "claim_text": "The document describes a controlled study.",
    "source_quote": data["document_text"].splitlines()[0],
}]}))
"""
        command = shlex.join([sys.executable, "-c", script])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "study.md"
            source.write_text("This document describes a controlled study.\n", encoding="utf-8")
            bundle = Path(tmp) / "bundle"
            args = [
                "run", "--input", str(source),
                "--rubric", str(ROOT / "rubrics/journal_club_appraisal.yaml"),
                "--out-dir", str(bundle), "--backend", "cli", "--single-shot",
            ]
            with patch.dict(os.environ, {"SYNTROPY_EVAL_CLI_CMD": "unused-executable"}):
                self.assertEqual(main([*args, "--cli-cmd", command]), 0)
            self.assertEqual(main(["verify-report", str(bundle)]), 0)
            report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["claims"][0]["claim_id"], "CLI-CLAIM")
            self.assertEqual(report["counts"]["verified"], 1)

            with patch.dict(os.environ, {"SYNTROPY_EVAL_CLI_CMD": command}):
                self.assertEqual(main(args), 0)
            with patch.dict(os.environ, {"SYNTROPY_EVAL_CLI_CMD": ""}), redirect_stderr(StringIO()) as err:
                self.assertEqual(main(args), 2)
                self.assertIn("--cli-cmd", err.getvalue())

    def test_biomedical_manuscript_demo_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bio_out"
            rc = main(
                [
                    "run",
                    "--input",
                    str(ROOT / "examples/biomedical_manuscript/manuscript.md"),
                    "--rubric",
                    str(ROOT / "rubrics/manuscript_peer_review.yaml"),
                    "--findings",
                    str(ROOT / "examples/biomedical_manuscript/findings_demo.json"),
                    "--out-dir",
                    str(out_dir),
                    "--mode",
                    "offline",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(main(["verify-report", str(out_dir)]), 0)

            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["counts"]["total_findings"], 5)
            self.assertEqual(report["counts"]["verified"], 4)
            self.assertEqual(report["counts"]["quarantined"], 1)
            self.assertEqual(report["counts"]["mu_enforced"], 1)

            # Tamper check must fail verify-report
            (out_dir / "report.md").write_text("tampered\n", encoding="utf-8")
            self.assertEqual(main(["verify-report", str(out_dir)]), 1)

    def test_public_policy_receipt_demo_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "policy_out"
            rc = main(
                [
                    "run",
                    "--input",
                    str(ROOT / "examples/public_policy_receipt/transcript.md"),
                    "--rubric",
                    str(ROOT / "rubrics/public_policy_receipts.yaml"),
                    "--evidence",
                    str(ROOT / "examples/public_policy_receipt/primary_sources.json"),
                    "--findings",
                    str(ROOT / "examples/public_policy_receipt/findings_demo.json"),
                    "--out-dir",
                    str(out_dir),
                    "--mode",
                    "offline",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(main(["verify-report", str(out_dir)]), 0)

            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["counts"]["supported"], 1)
            self.assertEqual(report["counts"]["partially_supported"], 1)
            self.assertEqual(report["counts"]["contradicted"], 1)
            self.assertEqual(report["counts"]["mu_unresolved"], 1)
            self.assertEqual(report["counts"]["quarantined"], 1)

    def test_standalone_offline_structural_mode_without_findings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "auto_out"
            rc = main(
                [
                    "run",
                    "--input",
                    str(ROOT / "examples/biomedical_manuscript/manuscript.md"),
                    "--rubric",
                    str(ROOT / "rubrics/journal_club_appraisal.yaml"),
                    "--out-dir",
                    str(out_dir),
                    "--mode",
                    "offline",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(main(["verify-report", str(out_dir)]), 0)

    def test_llm_json_fences_and_null_fields_handled_safely(self) -> None:
        from syntropy_eval.evaluator import _parse_llm_json, findings_from_dicts

        fenced = '<think>\nReasoning trace.\n</think>\n```json\n{"findings": [{"criterion_id": "c1", "claim_text": "Claim", "source_quote": "Quote text here", "evidence_quote": null, "score": null, "evidence_ids": [null, ""], "missing_evidence_fields": [null]}]}\n```'
        parsed = _parse_llm_json(fenced)
        self.assertEqual(len(parsed), 1)
        findings = findings_from_dicts(parsed)
        self.assertEqual(findings[0].evidence_quote, "")
        self.assertEqual(findings[0].score, 0.0)
        self.assertEqual(findings[0].evidence_ids, ())
        self.assertEqual(findings[0].missing_evidence_fields, ())
        self.assertEqual(findings[0].proposed_verdict, "mu_unresolved")

    def test_per_criterion_loop_calls_each_criterion_and_dedupes_ids(self) -> None:
        from unittest.mock import patch

        from syntropy_eval.evaluator import (
            OpenAICompatibleJudge,
            evaluate_document,
            findings_from_dicts,
        )
        from syntropy_eval.ingest import ingest_text
        from syntropy_eval.rubric import load_rubric

        doc = ingest_text(
            "No isotype IgG control arm was included in this study.\n"
            "Statistical power justification and animal randomization logs were not reported.\n",
            source_name="paper.md",
        )
        rubric = load_rubric(ROOT / "rubrics/journal_club_appraisal.yaml")
        calls: list[str] = []

        def fake_propose(self, document, rub, criteria, evidence):
            crit = criteria[0]
            calls.append(crit.id)
            quote = (
                "No isotype IgG control arm was included in this study."
                if len(calls) % 2 == 1
                else "Statistical power justification and animal randomization logs were not reported."
            )
            return findings_from_dicts(
                [
                    {
                        "criterion_id": crit.id,
                        "claim_id": "C01",
                        "claim_text": f"Check {crit.id}",
                        "source_quote": quote,
                        "proposed_verdict": "supported",
                        "rationale": "Direct statement in source document.",
                        "score": 7.5,
                    }
                ]
            )

        with patch.object(OpenAICompatibleJudge, "_propose_for_criteria", new=fake_propose):
            judge = OpenAICompatibleJudge(api_key="dummy", per_criterion=True)
            report = evaluate_document(doc, rubric, mode="llm", judge=judge)

        self.assertEqual(len(calls), len(rubric.criteria))
        claim_ids = [c.claim_id for c in report.claims]
        self.assertEqual(claim_ids, ["C01", "C02", "C03", "C04"])
        self.assertEqual(report.counts["verified"], 4)

    def test_parallel_per_criterion_speed_and_transient_retry(self) -> None:
        import io
        import time
        import urllib.error
        from unittest.mock import patch

        from syntropy_eval.evaluator import OpenAICompatibleJudge, evaluate_document
        from syntropy_eval.ingest import ingest_text
        from syntropy_eval.rubric import load_rubric

        doc = ingest_text(
            "No isotype IgG control arm was included in this study.\n"
            "Statistical power justification and animal randomization logs were not reported.\n",
            source_name="paper.md",
        )
        rubric = load_rubric(ROOT / "rubrics/journal_club_appraisal.yaml")

        attempts = {"count": 0}

        class _FakeResp:
            def __init__(self, body: str) -> None:
                self._body = body

            def read(self) -> bytes:
                return self._body.encode("utf-8")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=180):
            payload = json.loads(req.data.decode("utf-8"))
            user_data = json.loads(payload["messages"][1]["content"])
            crit_id = user_data["rubric"]["criteria"][0]["id"]
            if crit_id == rubric.criteria[0].id:
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise urllib.error.HTTPError(
                        req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"rate limit")
                    )
            time.sleep(0.1)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "findings": [
                                            {
                                                "criterion_id": crit_id,
                                                "claim_id": "C01",
                                                "claim_text": f"Audited {crit_id}",
                                                "source_quote": "No isotype IgG control arm was included in this study.",
                                                "proposed_verdict": "supported",
                                                "rationale": "Explicit omission in text.",
                                                "score": 7.0,
                                            }
                                        ]
                                    }
                                )
                            }
                        }
                    ]
                }
            )
            return _FakeResp(body)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
            t0 = time.monotonic()
            judge = OpenAICompatibleJudge(
                api_key="dummy", per_criterion=True, criterion_workers=4, max_retries=2
            )
            report = evaluate_document(doc, rubric, mode="llm", judge=judge)
            elapsed = time.monotonic() - t0

        self.assertLess(elapsed, 0.30)
        self.assertEqual(attempts["count"], 2)
        self.assertEqual([c.criterion_id for c in report.claims], [c.id for c in rubric.criteria])
        self.assertEqual(report.counts["verified"], len(rubric.criteria))


if __name__ == "__main__":
    unittest.main()
