"""Tests for deterministic verbatim quote grounding, numeric audit, and MU gate."""

from __future__ import annotations

import unittest

from syntropy_eval.grounding import locate_verbatim_quote, verify_claim
from syntropy_eval.ingest import ingest_text
from syntropy_eval.models import PrimaryEvidence, RawClaimFinding, RubricCriterion


class GroundingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.doc = ingest_text(
            "# Results\n\n[00:15] Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).\n",
            source_name="fixture.md",
        )
        self.crit_text = RubricCriterion(
            id="rigor",
            title="Rigor",
            weight=1.0,
            check_type="text_rigor",
            requires_primary_evidence=False,
            description="Text rigor",
        )
        self.crit_ev = RubricCriterion(
            id="fidelity",
            title="Numeric Fidelity",
            weight=2.0,
            check_type="claim_vs_evidence",
            requires_primary_evidence=True,
            description="Requires evidence",
        )

    def test_locate_quote_ignores_markdown_and_timestamps(self) -> None:
        matched, start, end = locate_verbatim_quote(
            "Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            self.doc.raw_text,
        )
        self.assertTrue(matched)
        self.assertIsNotNone(start)
        self.assertIsNotNone(end)
        self.assertIn("42.5%", self.doc.raw_text[start:end])

    def test_quarantines_fabricated_quote(self) -> None:
        finding = RawClaimFinding(
            criterion_id="rigor",
            claim_id="Q-BAD-QUOTE",
            claim_text="Fabricated result.",
            source_quote="All 50 patients achieved complete remission at 12 months.",
            proposed_verdict="supported",
            rationale="Fabricated quote must be blocked.",
            score=9.0,
        )
        audit = verify_claim(finding, self.doc, self.crit_text, {})
        self.assertTrue(audit.quarantined)
        self.assertEqual(audit.quarantine_reason, "quote_not_found_in_source")
        self.assertEqual(audit.score, 0.0)

    def test_quarantines_phantom_numeric_figure_in_rationale(self) -> None:
        finding = RawClaimFinding(
            criterion_id="rigor",
            claim_id="Q-BAD-NUM",
            claim_text="Treated mice improved by 42.5%.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="The manuscript reports a 42.5% reduction with 98.7% survival across n = 12.",
            score=8.0,
        )
        audit = verify_claim(finding, self.doc, self.crit_text, {})
        self.assertTrue(audit.quarantined)
        self.assertIsNotNone(audit.quarantine_reason)
        self.assertIn("ungrounded_numeric_figure:98.7", audit.quarantine_reason)

    def test_enforces_mu_when_primary_evidence_required_or_missing_fields(self) -> None:
        finding = RawClaimFinding(
            criterion_id="fidelity",
            claim_id="Q-MU-REQ",
            claim_text="Claims 42.5% reduction matches external trial.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="Reported 42.5% reduction lacks attached external source.",
            score=8.5,
            evidence_ids=(),
            missing_evidence_fields=(),
        )
        audit = verify_claim(finding, self.doc, self.crit_ev, {})
        self.assertFalse(audit.quarantined)
        self.assertTrue(audit.mu_enforced)
        self.assertEqual(audit.effective_verdict, "mu_unresolved")

    def test_passes_with_verified_primary_evidence_quote(self) -> None:
        ev = {
            "EV-1": PrimaryEvidence(
                id="EV-1",
                title="Trial Registry",
                source="Registry Table 2",
                published_at="2026-11-01",
                excerpt="Primary endpoint confirmed a 42.5% score reduction (n = 12).",
            )
        }
        finding = RawClaimFinding(
            criterion_id="fidelity",
            claim_id="Q-OK-EV",
            claim_text="42.5% score reduction matches registry.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="Both source and Registry Table 2 report 42.5% reduction (n = 12).",
            score=9.5,
            evidence_ids=("EV-1",),
            evidence_quote="Primary endpoint confirmed a 42.5% score reduction (n = 12).",
        )
        audit = verify_claim(finding, self.doc, self.crit_ev, ev)
        self.assertFalse(audit.quarantined)
        self.assertFalse(audit.mu_enforced)
        self.assertEqual(audit.effective_verdict, "supported")
        self.assertTrue(audit.evidence_verified)


if __name__ == "__main__":
    unittest.main()
