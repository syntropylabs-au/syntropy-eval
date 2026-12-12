"""Integration tests for the zero-dependency local web workbench server."""

from __future__ import annotations

import json
import os
import shutil
import socket
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import patch

from syntropy_eval import server as workbench
from syntropy_eval.evaluator import OpenAICompatibleJudge

ROOT = Path(__file__).resolve().parent.parent
AUDIT_PAYLOAD = {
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


class WorkbenchServerTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.temp_dir = Path(temp_dir.name)
        self.server = self._create_server()

    def _create_server(self) -> workbench.ThreadingHTTPServer:
        # Send HTTP over connected sockets so these tests need no listening port.
        with (
            patch.object(workbench.ThreadingHTTPServer, "server_bind"),
            patch.object(workbench.ThreadingHTTPServer, "server_activate"),
        ):
            server = workbench.create_workbench_server(
                port=0,
                runs_dir=self.temp_dir / "runs",
                rubrics_dir=ROOT / "rubrics",
            )
        self.addCleanup(server.server_close)
        return server

    def _request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str | None] | None = None,
        body: bytes = b"",
    ) -> tuple[int, bytes]:
        request_headers: dict[str, str | None] = {"Host": "127.0.0.1:8765"}
        if method == "POST":
            request_headers.update({"Content-Type": "application/json", "Content-Length": str(len(body))})
        if headers:
            request_headers.update(headers)
        lines = [f"{method} {path} HTTP/1.1"]
        lines.extend(f"{name}: {value}" for name, value in request_headers.items() if value is not None)
        request = "\r\n".join(lines).encode("ascii") + b"\r\n\r\n" + body

        client, handler_socket = socket.socketpair()
        with client, handler_socket:
            client.settimeout(5)
            thread = threading.Thread(
                target=self.server.finish_request,
                args=(handler_socket, ("127.0.0.1", 0)),
                daemon=True,
            )
            thread.start()
            try:
                client.sendall(request)
                with HTTPResponse(client) as response:
                    response.begin()
                    return response.status, response.read()
            finally:
                thread.join(timeout=5)

    def _audit(self, **overrides: str) -> tuple[int, dict]:
        body = json.dumps(AUDIT_PAYLOAD | overrides).encode("utf-8")
        status, response = self._request("POST", "/api/audit", body=body)
        return status, json.loads(response)

    def _assert_json_error(self, expected_status: int, response: tuple[int, bytes]) -> str:
        status, raw = response
        self.assertEqual(status, expected_status)
        error = json.loads(raw)
        self.assertFalse(error["ok"])
        self.assertIsInstance(error["error"], str)
        return error["error"]

    def test_workbench_serves_ui_meta_runs_offline_audit_and_blocks_traversal(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake-key"}):
            status, html_body = self._request("GET", "/")
            self.assertEqual(status, 200)
            self.assertIn(b"syntropy-eval Workbench", html_body)
            self.assertIn(b'<meta name="color-scheme" content="light dark">', html_body)

            status, meta_raw = self._request("GET", "/api/meta")
            self.assertEqual(status, 200)
            self.assertNotIn(b"fake-key", meta_raw)
            meta = json.loads(meta_raw)
            self.assertTrue(meta["ok"])
            self.assertTrue(meta["keys"]["openai_key_set"])
            self.assertEqual(len(meta["rubrics"]), 5)

            status, result_raw = self._request(
                "POST",
                "/api/audit",
                headers={"Origin": "http://127.0.0.1:8765", "Content-Type": "Application/JSON; charset=utf-8"},
                body=json.dumps(AUDIT_PAYLOAD).encode("utf-8"),
            )
            self.assertEqual(status, 200)
            result = json.loads(result_raw)
            self.assertTrue(result["ok"])
            self.assertEqual(result["counts"]["verified"], 4)
            self.assertEqual(result["counts"]["criteria_total"], 4)
            self.assertEqual(result["counts"]["criteria_covered"], 4)
            self.assertEqual(result["counts"]["criteria_uncovered"], 0)
            self.assertEqual(result["counts"]["coverage_weight_pct"], 100)

            status, meta_raw = self._request("GET", "/api/meta")
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(meta_raw)["runs"][0]["counts"], result["counts"])

            status, report_html = self._request("GET", result["report_html"])
            self.assertEqual(status, 200)
            self.assertIn(b"Journal Club Rubric", report_html)
            self.assertIn(b"Criterion coverage: 4/4 (100% rubric weight)", report_html)
            self.assertNotIn(b"incomplete coverage", report_html)

            status, _ = self._request("GET", "/runs/../etc/passwd")
            self.assertIn(status, (400, 404))

    def test_requires_loopback_host(self) -> None:
        for host in ["127.0.0.1", "LOCALHOST:8765", "[::1]", "[::1]:8765"]:
            with self.subTest(host=host):
                status, _ = self._request("GET", "/api/meta", headers={"Host": host})
                self.assertEqual(status, 200)
        for host in [None, "example.invalid", "127.0.0.1.example.invalid", "localhost:bad"]:
            with self.subTest(host=host):
                for method, path in [("GET", "/"), ("GET", "/api/meta"), ("POST", "/api/audit")]:
                    self._assert_json_error(403, self._request(method, path, headers={"Host": host}))

    def test_requires_same_origin_for_post_when_present(self) -> None:
        for origin in [
            "http://example.invalid:8765",
            "http://localhost:8765",
            "http://127.0.0.1:1234",
            "http://127.0.0.1",
            "https://127.0.0.1:8765",
            "null",
        ]:
            with self.subTest(origin=origin):
                self._assert_json_error(
                    403, self._request("POST", "/api/audit", headers={"Origin": origin}, body=b"{}")
                )
        status, response = self._request(
            "POST", "/api/audit", headers={"Host": "LOCALHOST", "Origin": "http://localhost:80"}, body=b"{}"
        )
        self.assertEqual(status, 400)
        self.assertIn("Unknown rubric_id", json.loads(response)["error"])

    def test_rejects_wrong_or_missing_content_type(self) -> None:
        for content_type in [None, "text/plain", "application/x-www-form-urlencoded"]:
            with self.subTest(content_type=content_type):
                self._assert_json_error(
                    415, self._request("POST", "/api/audit", headers={"Content-Type": content_type}, body=b"{}")
                )

    def test_rejects_invalid_lengths_and_json_bodies(self) -> None:
        for length in [None, "invalid", "-1", "0", str(15 * 1024 * 1024 + 1)]:
            with self.subTest(length=length):
                self._assert_json_error(
                    400, self._request("POST", "/api/audit", headers={"Content-Length": length}, body=b"{}")
                )
        for body in [b"[]", b"null", b"42", b'"text"', b"{", b"\xff"]:
            with self.subTest(body=body):
                self._assert_json_error(400, self._request("POST", "/api/audit", body=body))

    def test_times_out_while_reading_body(self) -> None:
        with patch.object(workbench, "_BODY_READ_TIMEOUT_SECONDS", 0.05):
            self._assert_json_error(
                408, self._request("POST", "/api/audit", headers={"Content-Length": "2"}, body=b"{")
            )

    def test_rejects_audits_at_concurrency_limit_and_recovers(self) -> None:
        with patch.object(workbench, "_MAX_CONCURRENT_AUDITS", 1):
            self.server = self._create_server()
        started = threading.Event()
        release = threading.Event()
        evaluate_document = workbench.evaluate_document

        def wait_for_release(*args, **kwargs):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Test did not release the audit slot")
            return evaluate_document(*args, **kwargs)

        with patch.object(workbench, "evaluate_document", side_effect=wait_for_release), ThreadPoolExecutor() as pool:
            first_audit = pool.submit(self._audit)
            try:
                self.assertTrue(started.wait(timeout=5))
                body = json.dumps(AUDIT_PAYLOAD).encode("utf-8")
                self._assert_json_error(429, self._request("POST", "/api/audit", body=body))
            finally:
                release.set()
            self.assertEqual(first_audit.result(timeout=5)[0], 200)
        self.assertEqual(self._audit()[0], 200)

    def test_custom_audit_uses_env_defaults_and_request_overrides(self) -> None:
        env = {
            "SYNTROPY_EVAL_API_KEY": "fake-custom-key",
            "SYNTROPY_EVAL_BASE_URL": "https://custom.example.invalid/v1",
            "SYNTROPY_EVAL_MODEL": "custom-model",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(OpenAICompatibleJudge, "propose_findings", autospec=True, return_value=[]) as propose,
        ):
            self.assertEqual(self._audit(mode="llm")[0], 200)
            judge = propose.call_args.args[0]
            self.assertEqual(judge.api_key, env["SYNTROPY_EVAL_API_KEY"])
            self.assertEqual(judge.base_url, env["SYNTROPY_EVAL_BASE_URL"])
            self.assertEqual(judge.model, env["SYNTROPY_EVAL_MODEL"])

            base_url = "https://override.example.invalid/v1"
            self.assertEqual(self._audit(mode="llm", base_url=base_url, model="override-model")[0], 200)
            judge = propose.call_args.args[0]
            self.assertEqual(judge.base_url, base_url)
            self.assertEqual(judge.model, "override-model")

        with (
            patch.dict(os.environ, {"SYNTROPY_EVAL_API_KEY": "fake-custom-key"}, clear=True),
            patch.object(OpenAICompatibleJudge, "propose_findings", autospec=True) as propose,
        ):
            status, result = self._audit(mode="llm")
            self.assertEqual(status, 400)
            self.assertIn("SYNTROPY_EVAL_BASE_URL", result["error"])
            propose.assert_not_called()

    def test_reserves_unique_run_directories_with_bounded_ids(self) -> None:
        runs_dir = self.temp_dir / "runs"
        with patch.object(workbench, "datetime") as clock, ThreadPoolExecutor(max_workers=8) as pool:
            clock.now.return_value = datetime(2026, 1, 1, tzinfo=timezone.utc)
            reservations = [pool.submit(workbench._reserve_run_dir, runs_dir, "a" * 100, "b" * 100) for _ in range(12)]
            directories = {reservation.result() for reservation in reservations}

        self.assertEqual(len(directories), 12)
        self.assertEqual(set(runs_dir.iterdir()), directories)
        self.assertTrue(all(p.is_dir() and len(p.name) == 80 for p in directories))
        self.assertTrue(any(p.name.endswith("-2") for p in directories))
        self.assertTrue(any(p.name.endswith("-12") for p in directories))

    def test_discovers_bundled_rubrics_without_source_checkout(self) -> None:
        package_dir = self.temp_dir / "installed" / "syntropy_eval"
        shutil.copytree(Path(workbench.__file__).parent / "rubrics", package_dir / "rubrics")
        with patch.object(workbench, "__file__", str(package_dir / "server.py")):
            rubrics_dir = workbench.default_rubrics_dir()
        self.assertEqual(rubrics_dir, (package_dir / "rubrics").resolve())
        self.assertEqual(len(workbench._list_rubrics(rubrics_dir)), 5)
        bundled = {path.name: path.read_bytes() for path in rubrics_dir.glob("*.yaml")}
        checkout = {path.name: path.read_bytes() for path in (ROOT / "rubrics").glob("*.yaml")}
        self.assertEqual(bundled, checkout)


if __name__ == "__main__":
    unittest.main()
