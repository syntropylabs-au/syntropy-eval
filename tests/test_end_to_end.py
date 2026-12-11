"""End-to-end CLI and report bundle verification tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from syntropy_eval.cli import main

ROOT = Path(__file__).resolve().parent.parent


class EndToEndTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
