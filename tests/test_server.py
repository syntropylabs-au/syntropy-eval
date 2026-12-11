"""Integration tests for the zero-dependency local web workbench server."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from syntropy_eval.server import create_workbench_server

ROOT = Path(__file__).resolve().parent.parent


class WorkbenchServerTests(unittest.TestCase):
    def test_workbench_serves_ui_meta_runs_offline_audit_and_blocks_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy-api-token-must-not-leak"}, clear=False):
                server = create_workbench_server(
                    host="127.0.0.1",
                    port=0,
                    runs_dir=Path(tmp) / "runs",
                    rubrics_dir=ROOT / "rubrics",
                )
                port = server.server_address[1]
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{port}"

                    html_body = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
                    self.assertIn("syntropy-eval Workbench", html_body)
                    self.assertIn('<meta name="color-scheme" content="light dark">', html_body)

                    meta_raw = urllib.request.urlopen(f"{base}/api/meta", timeout=5).read().decode("utf-8")
                    self.assertNotIn("dummy-api-token-must-not-leak", meta_raw)
                    meta = json.loads(meta_raw)
                    self.assertTrue(meta["ok"])
                    self.assertTrue(meta["keys"]["openai_key_set"])
                    self.assertEqual(len(meta["rubrics"]), 5)

                    req_body = json.dumps(
                        {
                            "source_kind": "text",
                            "source_value": (
                                "## Methods\n\nPatients were randomized 1:1 with placebo controls.\n\n"
                                "## Results\n\nPrimary endpoint improved across cohorts (p = 0.004).\n"
                            ),
                            "filename": "note.md",
                            "rubric_id": "journal_club_appraisal",
                            "mode": "offline",
                            "verify_trials": False,
                        }
                    ).encode("utf-8")
                    req = urllib.request.Request(
                        f"{base}/api/audit",
                        data=req_body,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    res = json.loads(urllib.request.urlopen(req, timeout=10).read().decode("utf-8"))
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["counts"]["verified"], 4)

                    report_html = urllib.request.urlopen(
                        f"{base}{res['report_html']}", timeout=5
                    ).read().decode("utf-8")
                    self.assertIn("Journal Club Rubric", report_html)

                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(f"{base}/runs/../etc/passwd", timeout=5)
                    self.assertIn(ctx.exception.code, (400, 404))
                    ctx.exception.close()
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
