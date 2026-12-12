"""Tests for deterministic verbatim quote grounding, numeric audit, and MU gate."""

from __future__ import annotations

import unittest
from dataclasses import replace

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
        self.assertFalse(audit.evidence_verified)
        self.assertTrue(audit.mu_enforced)
        self.assertEqual(audit.effective_verdict, "mu_unresolved")

    def test_enforces_mu_when_cited_required_evidence_has_a_blank_quote(self) -> None:
        evidence = PrimaryEvidence(
            id="EV-1",
            title="Trial Registry",
            source="Registry",
            published_at="2026-11-01",
            excerpt="Primary endpoint confirmed a 42.5% score reduction (n = 12).",
        )
        finding = RawClaimFinding(
            criterion_id=self.crit_ev.id,
            claim_id="Q-MISSING-EV-QUOTE",
            claim_text="Treated mice showed a 42.5% reduction.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="The registry and source report the same result.",
            score=9.5,
            evidence_ids=(evidence.id,),
        )
        for quote in ("", " \t\n"):
            for verdict in ("supported", "contradicted", "partially_supported"):
                with self.subTest(quote=quote, verdict=verdict):
                    audit = verify_claim(
                        replace(finding, evidence_quote=quote, proposed_verdict=verdict),
                        self.doc,
                        self.crit_ev,
                        {evidence.id: evidence},
                    )
                    self.assertTrue(audit.quote_verified)
                    self.assertFalse(audit.quarantined)
                    self.assertFalse(audit.evidence_verified)
                    self.assertTrue(audit.mu_enforced)
                    self.assertEqual(audit.effective_verdict, "mu_unresolved")

    def test_passes_without_evidence_when_optional(self) -> None:
        finding = RawClaimFinding(
            criterion_id=self.crit_text.id,
            claim_id="Q-OPTIONAL-EV",
            claim_text="Treated mice showed a 42.5% reduction.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="The reduction is reported in the source document.",
            score=9.5,
        )
        audit = verify_claim(finding, self.doc, self.crit_text, {})
        self.assertFalse(audit.quarantined)
        self.assertTrue(audit.evidence_verified)
        self.assertFalse(audit.mu_enforced)
        self.assertEqual(audit.effective_verdict, "supported")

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

        title_only = RawClaimFinding(
            criterion_id="fidelity",
            claim_id="Q-TITLE-ONLY",
            claim_text="42.5% score reduction matches registry.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="Registry Table 2 confirms 42.5% reduction (n = 12).",
            score=9.5,
            evidence_ids=("EV-1",),
            evidence_quote="Registry primary record",
        )
        title_audit = verify_claim(title_only, self.doc, self.crit_ev, ev)
        self.assertTrue(title_audit.quarantined)
        self.assertEqual(title_audit.quarantine_reason, "evidence_quote_not_found")
        self.assertFalse(title_audit.evidence_verified)

    def test_published_at_year_in_evidence_passes_while_fabricated_number_fails(self) -> None:
        ev = {
            "EV-2": PrimaryEvidence(
                id="EV-2",
                title="Budget Baseline",
                source="Treasury Release",
                published_at="2026-12-01",
                excerpt="Primary baseline states a 42.5% reduction across $12.5M-$15.0M.",
            )
        }
        valid_year = RawClaimFinding(
            criterion_id="fidelity",
            claim_id="Q-YEAR-OK",
            claim_text="Treated mice showed 42.5% reduction per 2026 baseline.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="2026 Treasury Release cites $12.5M-$15.0M and 42.5% reduction.",
            score=9.0,
            evidence_ids=("EV-2",),
            evidence_quote="Primary baseline states a 42.5% reduction across $12.5M-$15.0M.",
        )
        ok_audit = verify_claim(valid_year, self.doc, self.crit_ev, ev)
        self.assertFalse(ok_audit.quarantined)

        bad_year = RawClaimFinding(
            criterion_id="fidelity",
            claim_id="Q-YEAR-BAD",
            claim_text="Treated mice showed 42.5% reduction per 2029 baseline.",
            source_quote="Treated mice showed a 42.5% reduction in score (n = 12, p = 0.004).",
            proposed_verdict="supported",
            rationale="Extrapolated to 2029 without evidence.",
            score=8.0,
            evidence_ids=("EV-2",),
        )
        bad_audit = verify_claim(bad_year, self.doc, self.crit_ev, ev)
        self.assertTrue(bad_audit.quarantined)
        self.assertEqual(bad_audit.quarantine_reason, "ungrounded_numeric_figure:2029")

    def test_european_middle_dot_decimals_ground_cleanly(self) -> None:
        dot_doc = ingest_text(
            "Sample size targeted 80 % power with two-sided type I error of 0\u00b705 to detect a mean difference of 4\u00b72.",
            source_name="cup_paper.md",
        )
        finding = RawClaimFinding(
            criterion_id="rigor",
            claim_id="Q-MIDDOT-OK",
            claim_text="Trial specifies 80% power at two-sided alpha = 0.05 for a 4.2 difference.",
            source_quote="Sample size targeted 80 % power with two-sided type I error of 0.05 to detect a mean difference of 4.2.",
            proposed_verdict="supported",
            rationale="Explicit 0.05 type I error and 4.2 difference with 80% power.",
            score=9.0,
        )
        audit = verify_claim(finding, dot_doc, self.crit_text, {})
        self.assertFalse(audit.quarantined)

    def test_scientific_notation_and_thin_spaces_ground_cleanly(self) -> None:
        sci_doc = ingest_text(
            "Participants received 1 \u00d7 10^9 CFU daily across 15\u2009068 enrolled women (p = 1e-4).",
            source_name="sci.md",
        )
        ok_finding = RawClaimFinding(
            criterion_id="rigor",
            claim_id="SCI-OK",
            claim_text="Intervention delivered 1e9 CFU across 15,068 participants.",
            source_quote="Participants received 1 × 10^9 CFU daily across 15 068 enrolled women (p = 1e-4).",
            proposed_verdict="supported",
            rationale="Verified 1x10^9 dose across 15068 women at 1e-4 significance.",
            score=9.0,
        )
        self.assertFalse(verify_claim(ok_finding, sci_doc, self.crit_text, {}).quarantined)

        bad_finding = RawClaimFinding(
            criterion_id="rigor",
            claim_id="SCI-BAD",
            claim_text="Dose was 2e9 CFU.",
            source_quote="Participants received 1 × 10^9 CFU daily across 15 068 enrolled women (p = 1e-4).",
            proposed_verdict="supported",
            rationale="Reports fabricated 2 × 10^9 CFU dose.",
            score=7.0,
        )
        bad_audit = verify_claim(bad_finding, sci_doc, self.crit_text, {})
        self.assertTrue(bad_audit.quarantined)
        self.assertIn("sci:2e9", bad_audit.quarantine_reason or "")


if __name__ == "__main__":
    unittest.main()
