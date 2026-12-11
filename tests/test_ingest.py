"""Tests for deterministic Markdown/transcript ingestion and SHA-256 receipts."""

from __future__ import annotations

import unittest

from syntropy_eval.ingest import ingest_text


class IngestTests(unittest.TestCase):
    def test_markdown_section_parsing_and_hash(self) -> None:
        doc_text = "# Title\n\nIntro line.\n\n## Methods\n\nMice n = 8.\n\n## Results\n\np = 0.01.\n"
        doc1 = ingest_text(doc_text, source_name="paper.md")
        doc2 = ingest_text(doc_text, source_name="paper.md")
        self.assertEqual(doc1.format_kind, "markdown")
        self.assertEqual(doc1.sha256, doc2.sha256)
        self.assertEqual([s.heading for s in doc1.sections], ["Title", "Methods", "Results"])
        self.assertEqual(doc1.sections[1].content, "Mice n = 8.")

    def test_transcript_timestamp_parsing(self) -> None:
        raw = (
            "[00:10] Host: Welcome.\n"
            "[00:35] Guest: Spending is $833.2 billion.\n"
            "[01:02:15] Host: Thank you.\n"
        )
        doc = ingest_text(raw, source_name="interview.md")
        self.assertEqual(doc.format_kind, "transcript")
        self.assertEqual(len(doc.sections), 3)
        self.assertEqual(doc.sections[0].timestamp, "00:10")
        self.assertEqual(doc.sections[2].timestamp, "01:02:15")
        self.assertIn("$833.2 billion", doc.sections[1].content)


if __name__ == "__main__":
    unittest.main()
