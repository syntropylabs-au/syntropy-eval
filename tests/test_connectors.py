"""Offline tests for PMC JATS/BioC, YouTube captions, subtitle, and PDF connectors."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from syntropy_eval.cli import main
from syntropy_eval.connectors import (
    auto_fetch_trial_evidence,
    budget_document_text,
    extract_nct_ids,
    extract_youtube_video_id,
    fetch_pmc_document,
    fetch_youtube_transcript,
    ingest_pdf_file,
    parse_bioc_json,
    parse_clinicaltrials_study,
    parse_pmc_jats_xml,
    parse_subtitle_text,
    parse_youtube_timedtext_xml,
)
from syntropy_eval.ingest import ingest_text


class ConnectorTests(unittest.TestCase):
    def test_parse_pmc_jats_xml_and_drop_references(self) -> None:
        xml_bytes = b"""<?xml version="1.0" encoding="UTF-8"?>
        <article>
          <front>
            <article-meta>
              <title-group><article-title>Double-Blind Trial of Therapy X</article-title></title-group>
              <abstract><p>Randomized double-blind placebo-controlled trial (n = 120).</p></abstract>
            </article-meta>
          </front>
          <body>
            <sec sec-type="methods"><title>Methods</title><p>Patients were randomized 1:1 with central allocation concealment.</p></sec>
            <sec sec-type="results"><title>Results</title><p>Primary endpoint met (p = 0.004).</p></sec>
            <sec sec-type="ref-list"><title>References</title><p>1. Doe et al.</p></sec>
          </body>
        </article>
        """
        md = parse_pmc_jats_xml(xml_bytes, "PMC999999")
        self.assertIn("# Double-Blind Trial of Therapy X", md)
        self.assertIn("## Abstract", md)
        self.assertIn("## Methods", md)
        self.assertIn("## Results", md)
        self.assertNotIn("Doe et al.", md)

    def test_fetch_pmc_document_falls_back_to_bioc(self) -> None:
        bioc_payload = json.dumps(
            {
                "documents": [
                    {
                        "passages": [
                            {"infons": {"type": "front"}, "text": "Multicenter RCT on Glycemic Control"},
                            {"infons": {"section_type": "ABSTRACT", "type": "paragraph"}, "text": "Double-blind study with 200 participants."},
                            {"infons": {"section_type": "METHODS", "type": "paragraph"}, "text": "Power calculation targeted 90% power."},
                            {"infons": {"section_type": "REF", "type": "ref"}, "text": "Excluded Reference Entry"},
                        ]
                    }
                ]
            }
        ).encode("utf-8")

        def fake_get(url: str, **kwargs) -> bytes:
            if "europepmc" in url:
                raise TimeoutError("simulated Europe PMC timeout")
            if "efetch" in url:
                raise TimeoutError("simulated NCBI efetch timeout")
            return bioc_payload

        with patch("syntropy_eval.connectors._http_get_bytes", side_effect=fake_get):
            doc = fetch_pmc_document("123456")

        self.assertEqual(doc.source_name, "PMC123456.md")
        self.assertIn("Multicenter RCT on Glycemic Control", doc.raw_text)
        self.assertIn("Power calculation targeted 90% power.", doc.raw_text)
        self.assertNotIn("Excluded Reference Entry", doc.raw_text)

    def test_budget_document_prioritizes_methods_and_results_over_appendix(self) -> None:
        md = (
            "# Trial Title\n\nIntro\n\n"
            "## Abstract\n\nKey abstract findings.\n\n"
            "## Methods\n\nBlinded randomized design with n = 100.\n\n"
            "## Results\n\nPrimary outcome improved (p = 0.002).\n\n"
            "## Supplementary Material\n\n" + ("Extra noisy row. " * 200)
        )
        bounded = budget_document_text(md, max_chars=400)
        self.assertIn("## Methods", bounded)
        self.assertIn("## Results", bounded)
        self.assertNotIn("Extra noisy row. Extra noisy row. Extra noisy row.", bounded)

    def test_youtube_id_and_timedtext_and_vtt_parsing(self) -> None:
        self.assertEqual(extract_youtube_video_id("https://www.youtube.com/watch?v=rSCsONbYAlY&t=42s"), "rSCsONbYAlY")
        self.assertEqual(extract_youtube_video_id("https://youtu.be/AQj6sNDlLF8"), "AQj6sNDlLF8")
        self.assertEqual(extract_youtube_video_id("https://www.youtube.com/live/rSCsONbYAlY"), "rSCsONbYAlY")
        self.assertEqual(extract_youtube_video_id("rSCsONbYAlY"), "rSCsONbYAlY")

        timedtext_xml = (
            b"<transcript>"
            b'<text start="0.5" dur="4.0">We face a budget challenge.</text>'
            b'<text start="12.0" dur="5.0">Primary baseline is $833.2 billion.</text>'
            b'<text start="45.0" dur="4.0">Let us examine the four-year profile.</text>'
            b"</transcript>"
        )
        doc = parse_youtube_timedtext_xml(timedtext_xml, source_name="yt.md", segment_seconds=30.0)
        self.assertEqual(doc.format_kind, "transcript")
        self.assertEqual(len(doc.sections), 2)
        self.assertIn("[00:00] We face a budget challenge.", doc.raw_text)
        self.assertIn("[00:45] Let us examine the four-year profile.", doc.raw_text)

        watch_html = b'<html><script>var x = {"captionTracks":[{"baseUrl":"https://captions.example/tt?lang=en","languageCode":"en","kind":"asr"}]};</script></html>'
        with patch(
            "syntropy_eval.connectors._fetch_tracks_via_android_player",
            return_value=[],
        ), patch(
            "syntropy_eval.connectors._http_get_bytes",
            side_effect=[watch_html, timedtext_xml],
        ):
            yt_doc = fetch_youtube_transcript("https://www.youtube.com/watch?v=rSCsONbYAlY")
        self.assertEqual(yt_doc.source_name, "youtube_rSCsONbYAlY.md")
        self.assertEqual(len(yt_doc.sections), 2)

        srv3_xml = (
            b'<timedtext format="3"><body>'
            b'<p t="439" d="3080"><s>First sentence</s><s t="200"> continues.</s></p>'
            b'<p t="35000" d="2000"><s>Later sentence.</s></p>'
            b"</body></timedtext>"
        )
        srv3_doc = parse_youtube_timedtext_xml(srv3_xml, source_name="srv3.md", segment_seconds=30.0)
        self.assertEqual(len(srv3_doc.sections), 2)
        self.assertIn("[00:00] First sentence continues.", srv3_doc.raw_text)
        self.assertIn("[00:35] Later sentence.", srv3_doc.raw_text)

        vtt = (
            "WEBVTT\n\n"
            "00:00:02.000 --> 00:00:05.000\n"
            "<c>First spoken sentence.</c>\n\n"
            "00:01:05.000 --> 00:01:08.000\n"
            "Second spoken sentence.\n"
        )
        vtt_doc = parse_subtitle_text(vtt, source_name="talk.vtt")
        self.assertEqual(vtt_doc.format_kind, "transcript")
        self.assertIn("[00:02] First spoken sentence.", vtt_doc.raw_text)
        self.assertIn("[01:05] Second spoken sentence.", vtt_doc.raw_text)

    def test_ingest_pdf_file_uses_pdftotext_and_cli_validates_source_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            fake_proc = subprocess.CompletedProcess(
                args=["pdftotext"],
                returncode=0,
                stdout="# Clinical Study\fMethods randomized double-blind placebo.\n",
                stderr="",
            )
            with patch("shutil.which", return_value="/opt/homebrew/bin/pdftotext"), patch(
                "subprocess.run", return_value=fake_proc
            ):
                doc = ingest_pdf_file(pdf_path)

            self.assertEqual(doc.source_name, "sample.pdf")
            self.assertIn("Methods randomized double-blind placebo.", doc.raw_text)

            rc = main(
                [
                    "run",
                    "--input",
                    str(pdf_path),
                    "--pmc-id",
                    "PMC13850278",
                    "--rubric",
                    str(Path(__file__).resolve().parent.parent / "rubrics/manuscript_peer_review.yaml"),
                    "--out-dir",
                    str(Path(tmp) / "out"),
                ]
            )
            self.assertEqual(rc, 2)

    def test_clinicaltrials_nct_extraction_and_v2_parsing(self) -> None:
        doc = ingest_text(
            "Registered under NCT03475342 and follow-up nct01234567; duplicate NCT03475342.",
            source_name="rct.md",
        )
        self.assertEqual(extract_nct_ids(doc.raw_text), ["NCT03475342", "NCT01234567"])

        ct_json = json.dumps(
            {
                "protocolSection": {
                    "identificationModule": {
                        "nctId": "NCT03475342",
                        "briefTitle": "World Maternal Antifibrinolytic Trial_2",
                    },
                    "statusModule": {
                        "overallStatus": "COMPLETED",
                        "startDateStruct": {"date": "2019-08-24"},
                    },
                    "sponsorCollaboratorsModule": {
                        "leadSponsor": {"name": "LSHTM"}
                    },
                    "designModule": {
                        "phases": ["PHASE3"],
                        "designInfo": {
                            "allocation": "RANDOMIZED",
                            "interventionModel": "PARALLEL",
                            "maskingInfo": {
                                "masking": "QUADRUPLE",
                                "whoMasked": ["PARTICIPANT", "INVESTIGATOR"],
                            },
                        },
                        "enrollmentInfo": {"count": 15068, "type": "ACTUAL"},
                    },
                    "outcomesModule": {
                        "primaryOutcomes": [
                            {
                                "measure": "Postpartum Haemorrhage",
                                "timeFrame": "24 hours",
                                "description": "Estimated blood loss > 500 mL.",
                            }
                        ]
                    },
                }
            }
        ).encode("utf-8")

        ev = parse_clinicaltrials_study(ct_json, "NCT03475342")
        self.assertEqual(ev.id, "NCT03475342")
        self.assertEqual(ev.published_at, "2019-08-24")
        self.assertIn("15068 (ACTUAL)", ev.excerpt)
        self.assertIn("Postpartum Haemorrhage [Time Frame: 24 hours]", ev.excerpt)

        def fake_get(url: str, **kwargs) -> bytes:
            if "NCT03475342" in url:
                return ct_json
            raise TimeoutError("ignore secondary failure")

        with patch("syntropy_eval.connectors._http_get_bytes", side_effect=fake_get):
            records = auto_fetch_trial_evidence(doc)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].id, "NCT03475342")


if __name__ == "__main__":
    unittest.main()
