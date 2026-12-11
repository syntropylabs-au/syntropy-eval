"""Tests for YAML rubric parser and schema validation."""

from __future__ import annotations

import unittest
from pathlib import Path

from syntropy_eval.rubric import load_rubric, parse_yaml_mapping, validate_rubric

ROOT = Path(__file__).resolve().parent.parent


class RubricTests(unittest.TestCase):
    def test_all_bundled_rubrics_validate(self) -> None:
        rubric_files = sorted((ROOT / "rubrics").glob("*.yaml"))
        self.assertEqual(len(rubric_files), 5)
        for path in rubric_files:
            pack = load_rubric(path)
            self.assertGreaterEqual(len(pack.criteria), 4)
            self.assertGreater(sum(c.weight for c in pack.criteria), 0.0)

    def test_stdlib_yaml_parser_comments_and_types(self) -> None:
        raw = """
# Comment line
id: sample_pack
version: "1.0.0"
domain: biomedical
title: Sample Pack # inline comment
description: Deterministic check
criteria:
  - id: c1
    title: Controls
    weight: 2.0
    check_type: text_rigor
    requires_primary_evidence: false
    description: Check controls # keep # inside? no space before # works cleanly
    guidance:
      - First check
      - Second check
"""
        parsed = parse_yaml_mapping(raw)
        pack = validate_rubric(parsed)
        self.assertEqual(pack.id, "sample_pack")
        self.assertFalse(pack.criteria[0].requires_primary_evidence)
        self.assertEqual(pack.criteria[0].guidance, ("First check", "Second check"))

    def test_rejects_duplicate_criteria_and_bad_weight(self) -> None:
        bad = {
            "id": "bad_pack",
            "version": "1.0.0",
            "domain": "general",
            "title": "Bad Pack",
            "description": "Invalid",
            "criteria": [
                {
                    "id": "dup",
                    "title": "One",
                    "weight": 1.0,
                    "check_type": "text_rigor",
                    "requires_primary_evidence": False,
                    "description": "A",
                },
                {
                    "id": "dup",
                    "title": "Two",
                    "weight": 1.0,
                    "check_type": "text_rigor",
                    "requires_primary_evidence": False,
                    "description": "B",
                },
            ],
        }
        with self.assertRaises(ValueError):
            validate_rubric(bad)

        bad["criteria"][1]["id"] = "c2"
        bad["criteria"][1]["weight"] = 0
        with self.assertRaises(ValueError):
            validate_rubric(bad)


if __name__ == "__main__":
    unittest.main()
