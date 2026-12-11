"""Offline subprocess judge tests using the test suite's Python interpreter."""

from __future__ import annotations

import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from syntropy_eval import SubprocessCLIBackend, ingest_text, load_rubric

ROOT = Path(__file__).resolve().parent.parent
QUOTE = "The study reports participant enrollment criteria."
JUDGE_SCRIPT = """
import json
import os
import sys
from pathlib import Path

prompt = sys.stdin.read()
assert "evidence-grounded audit engine" in prompt
data = json.loads(prompt.splitlines()[-1])
findings = [
    {
        "criterion_id": criterion["id"],
        "claim_id": "C01",
        "claim_text": "Enrollment criteria were reported.",
        "source_quote": data["document_text"].strip(),
    }
    for criterion in data["rubric"]["criteria"]
]
output = json.dumps({"findings": findings})
if len(sys.argv) == 3:
    assert sys.argv[1] == "--model=test model"
    output_file = Path(sys.argv[2].split("=", 1)[1])
    assert output_file.is_file()
    output_file.write_text(output, encoding="utf-8")
    print("progress on stdout")
elif len(sys.argv) == 2:
    assert Path(sys.argv[1]).is_file()
    assert os.environ["CLI_TEST_SETTING"] == "enabled"
    assert Path("working-directory-marker").is_file()
    print(output)
else:
    print(output)
"""


class SubprocessCLIBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = ingest_text(QUOTE, source_name="study.md")
        self.rubric = load_rubric(ROOT / "rubrics/journal_club_appraisal.yaml")

    def test_per_criterion_reads_output_file_and_dedupes_claim_ids(self) -> None:
        judge = SubprocessCLIBackend(
            command=[
                sys.executable, "-c", JUDGE_SCRIPT, "--model={model}", "--output={output_file}"
            ],
            model="test model",
            criterion_workers=2,
        )
        findings = judge.propose_findings(self.doc, self.rubric, ())
        self.assertEqual([f.criterion_id for f in findings], [c.id for c in self.rubric.criteria])
        self.assertEqual(len({f.claim_id for f in findings}), len(self.rubric.criteria))
        self.assertTrue(all(f.source_quote == QUOTE for f in findings))
        self.assertEqual(judge.last_usage["backend"], "cli")
        self.assertEqual(judge.last_usage["calls"], len(self.rubric.criteria))
        self.assertGreater(judge.last_usage["prompt_chars"], len(QUOTE))
        self.assertGreater(judge.last_usage["output_chars"], len(QUOTE))
        self.assertGreater(judge.last_usage["duration_s"], 0)

    def test_single_shot_falls_back_to_stdout_when_file_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "working-directory-marker").touch()
            judge = SubprocessCLIBackend(
                command=shlex.join([sys.executable, "-c", JUDGE_SCRIPT, "{output_file}"]),
                per_criterion=False,
                cwd=directory,
                extra_env={"CLI_TEST_SETTING": "enabled"},
            )
            findings = judge.propose_findings(self.doc, self.rubric, ())
        self.assertEqual([f.criterion_id for f in findings], [c.id for c in self.rubric.criteria])
        self.assertEqual(judge.last_usage["calls"], 1)

    def test_retries_failed_exit_and_resets_usage_on_the_next_audit(self) -> None:
        script = """
import sys
from pathlib import Path

attempt_marker = Path("first-attempt")
if not attempt_marker.exists():
    attempt_marker.touch()
    sys.exit(2)
""" + JUDGE_SCRIPT
        with tempfile.TemporaryDirectory() as directory:
            judge = SubprocessCLIBackend(
                command=[sys.executable, "-c", script], per_criterion=False, cwd=directory
            )
            findings = judge.propose_findings(self.doc, self.rubric, ())
            self.assertEqual(len(findings), len(self.rubric.criteria))
            self.assertEqual(judge.last_usage["calls"], 2)
            first_prompt_chars = judge.last_usage["prompt_chars"]
            self.assertEqual(judge.propose_findings(self.doc, self.rubric, ()), findings)
            self.assertEqual(judge.last_usage["calls"], 1)
            self.assertEqual(first_prompt_chars, 2 * judge.last_usage["prompt_chars"])

    def test_rejects_empty_command(self) -> None:
        for command in (" ", []):
            with self.subTest(command=command), self.assertRaisesRegex(ValueError, "command is required"):
                SubprocessCLIBackend(command=command)

    def test_reports_nonzero_exit_and_malformed_json(self) -> None:
        for script, error in (
            ("raise SystemExit(7)", "exited with status 7"),
            ("print('invalid JSON')", "invalid findings JSON"),
        ):
            with self.subTest(script=script):
                judge = SubprocessCLIBackend(
                    command=[sys.executable, "-c", script], per_criterion=False, max_retries=0
                )
                with self.assertRaisesRegex(RuntimeError, error):
                    judge.propose_findings(self.doc, self.rubric, ())
                self.assertEqual(judge.last_usage["calls"], 1)

    def test_reports_timeout(self) -> None:
        judge = SubprocessCLIBackend(
            command=[sys.executable, "-c", "import time; time.sleep(10)"],
            per_criterion=False,
            timeout_seconds=1,
            max_retries=0,
        )
        with self.assertRaisesRegex(RuntimeError, "timed out after 1 seconds"):
            judge.propose_findings(self.doc, self.rubric, ())
        self.assertEqual(judge.last_usage["calls"], 1)
