"""Zero-dependency real-world ingestion connectors for PMC papers, YouTube captions, subtitles, and PDFs."""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .ingest import ingest_text
from .models import ParsedDocument, PrimaryEvidence

_PMC_ID_RE = re.compile(r"^(?:PMC)?(\d+)$", re.IGNORECASE)
_NCT_ID_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_YT_PATTERNS = (
    re.compile(r"(?:v=|/v/|/embed/|/live/|/shorts/)([A-Za-z0-9_-]{11})"),
    re.compile(r"youtu\.be/([A-Za-z0-9_-]{11})"),
    re.compile(r"^([A-Za-z0-9_-]{11})$"),
)
_TS_LINE_RE = re.compile(
    r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")

DEFAULT_MAX_CHARS = 60000


def _http_get_bytes(
    url: str,
    *,
    timeout_seconds: int = 45,
    max_retries: int = 2,
    headers: dict[str, str] | None = None,
) -> bytes:
    """Fetch URL bytes with bounded exponential backoff on transient HTTP/network failures."""
    req_headers = {
        "User-Agent": "syntropy-eval/0.4 (+https://github.com/syntropylabs-au/syntropy-eval)",
        **(headers or {}),
    }
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=req_headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt >= max_retries:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
        time.sleep(1.0 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _clean_inline_text(text: str) -> str:
    return _MULTI_SPACE_RE.sub(" ", html.unescape(text or "")).strip()


def budget_document_text(markdown: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Deterministically bound long documents while prioritizing core sections over appendices."""
    if max_chars <= 0 or len(markdown) <= max_chars:
        return markdown

    parts = [p for p in re.split(r"(?m)(?=^#{1,2}\s+)", markdown) if p]
    if len(parts) <= 1:
        suffix = "\n\n[Truncated for context budget]"
        return markdown[: max(1, max_chars - len(suffix))].rstrip() + suffix

    def _priority(heading_block: str, idx: int) -> tuple[int, int]:
        lines = heading_block.splitlines()
        first_line = lines[0].lower() if lines else ""
        if idx == 0 or first_line.startswith("# ") or "abstract" in first_line:
            return (0, idx)
        if any(
            k in first_line
            for k in ("method", "material", "patient", "design", "protocol", "statistical", "result", "finding")
        ):
            return (1, idx)
        if any(k in first_line for k in ("discussion", "conclusion", "limitation", "introduction", "background")):
            return (2, idx)
        if any(k in first_line for k in ("supplement", "appendix", "reference", "acknowledg", "funding", "conflict")):
            return (4, idx)
        return (3, idx)

    indexed = sorted(
        [(idx, _priority(part, idx), part) for idx, part in enumerate(parts)],
        key=lambda item: item[1],
    )
    selected_indices: set[int] = set()
    used = 0
    note = "\n\n[Additional low-priority sections omitted for context budget]\n"
    limit = max(200, max_chars - len(note))
    for idx, _, part in indexed:
        if used + len(part) <= limit or not selected_indices:
            selected_indices.add(idx)
            used += len(part)

    kept = "".join(part for idx, part in enumerate(parts) if idx in selected_indices)
    if len(kept) > limit:
        kept = kept[:limit].rstrip()
    if len(selected_indices) < len(parts):
        return kept.rstrip() + note
    return kept


def _xml_section_text(elem: ET.Element) -> str:
    return _clean_inline_text(" ".join(elem.itertext()))


def parse_pmc_jats_xml(xml_bytes: bytes, pmcid: str) -> str:
    """Convert Europe PMC / JATS full-text XML into clean Markdown preserving core sections."""
    root = ET.fromstring(xml_bytes)
    title_el = root.find(".//front//article-title")
    title = _xml_section_text(title_el) if title_el is not None else pmcid

    lines: list[str] = [f"# {title}", ""]

    abstract_el = root.find(".//front//abstract")
    if abstract_el is not None:
        lines.append("## Abstract")
        lines.append("")
        paras = [
            _xml_section_text(p) for p in abstract_el.findall(".//p") if _xml_section_text(p)
        ]
        if paras:
            lines.extend(paras)
        else:
            abs_txt = _xml_section_text(abstract_el)
            if abs_txt:
                lines.append(abs_txt)
        lines.append("")

    skip_sec_types = {"ref-list", "references", "ack", "acknowledgments", "notes", "fn-group"}
    body = root.find(".//body")
    if body is not None:
        for sec in body.findall("./sec"):
            sec_type = (sec.get("sec-type") or "").lower()
            sec_title_el = sec.find("title")
            sec_title = _xml_section_text(sec_title_el) if sec_title_el is not None else "Section"
            if sec_type in skip_sec_types or sec_title.lower() in skip_sec_types:
                continue
            lines.append(f"## {sec_title}")
            lines.append("")
            sub_paras = [
                _xml_section_text(p)
                for p in sec.findall(".//p")
                if _xml_section_text(p)
            ]
            if sub_paras:
                lines.extend(sub_paras)
            lines.append("")

        if len(body.findall("./sec")) == 0:
            body_paras = [_xml_section_text(p) for p in body.findall(".//p") if _xml_section_text(p)]
            if body_paras:
                lines.extend(["## Body", "", *body_paras, ""])

    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip() + "\n"


def parse_bioc_json(raw_bytes: bytes, pmcid: str) -> str:
    """Convert NCBI BioC JSON Open Access full text into clean section Markdown."""
    data = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(data, list):
        doc_obj = data[0] if data else {}
    elif isinstance(data, dict) and "documents" in data:
        doc_obj = data["documents"][0] if data["documents"] else {}
    else:
        doc_obj = data if isinstance(data, dict) else {}

    passages = doc_obj.get("passages") or []
    if not isinstance(passages, list) or not passages:
        raise ValueError(f"BioC payload for {pmcid} contained no passages")

    title = pmcid
    sections: dict[str, list[str]] = {}
    skip_sections = {"REF", "ACK", "ACK_FUND", "COMP_INT", "SUPPL", "AUTH_CONT"}

    for p in passages:
        if not isinstance(p, dict):
            continue
        inf = p.get("infons") or {}
        sec_type = str(inf.get("section_type") or inf.get("type") or "").upper()
        p_type = str(inf.get("type") or "").lower()
        text = _clean_inline_text(str(p.get("text") or ""))
        if not text:
            continue
        if p_type in ("front", "title") and title == pmcid and len(text) > 12:
            title = text
            continue
        if sec_type in skip_sections or p_type in ("ref", "table", "fig_caption"):
            continue
        heading = sec_type.title() if sec_type else "Body"
        if p_type.startswith("title"):
            sections.setdefault(heading, []).append(f"### {text}")
        else:
            sections.setdefault(heading, []).append(text)

    lines = [f"# {title}", ""]
    for heading, items in sections.items():
        lines.append(f"## {heading}")
        lines.append("")
        lines.extend(items)
        lines.append("")
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip() + "\n"


def normalize_pmcid(pmcid: str) -> str:
    """Normalize and validate a PubMed Central identifier (e.g., PMC13850278)."""
    clean = pmcid.strip().upper()
    m = _PMC_ID_RE.match(clean)
    if not m:
        raise ValueError(f"Invalid PMC ID {pmcid!r}; expected e.g. 'PMC13850278'")
    return f"PMC{m.group(1)}"


def fetch_pmc_document(
    pmcid: str,
    *,
    timeout_seconds: int = 45,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ParsedDocument:
    """Fetch open-access full text from Europe PMC XML, NCBI efetch XML, or NCBI BioC JSON."""
    canonical = normalize_pmcid(pmcid)
    epmc_url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{canonical}/fullTextXML"
    efetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={canonical}&retmode=xml"
    bioc_url = f"https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/{canonical}/unicode"

    markdown: str | None = None
    errors: list[str] = []
    for label, url, parser in (
        ("EuropePMC", epmc_url, parse_pmc_jats_xml),
        ("NCBI efetch", efetch_url, parse_pmc_jats_xml),
        ("NCBI BioC", bioc_url, parse_bioc_json),
    ):
        try:
            raw_bytes = _http_get_bytes(url, timeout_seconds=timeout_seconds, max_retries=1)
            candidate = parser(raw_bytes, canonical)
            if candidate and len(candidate.strip()) >= 100:
                markdown = candidate
                break
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    if not markdown or len(markdown.strip()) < 100:
        raise RuntimeError(
            f"Unable to fetch open-access full text for {canonical}: {'; '.join(errors)}"
        )

    bounded = budget_document_text(markdown, max_chars=max_chars)
    return ingest_text(bounded, source_name=f"{canonical}.md")


def extract_youtube_video_id(url_or_id: str) -> str:
    """Extract the 11-character YouTube video ID from a URL or bare ID."""
    target = url_or_id.strip()
    for pat in _YT_PATTERNS:
        m = pat.search(target)
        if m:
            return m.group(1)
    raise ValueError(f"Could not extract YouTube video ID from {url_or_id!r}")


def _format_mmss(total_seconds: float) -> str:
    secs = max(0, int(total_seconds))
    hours, rem = divmod(secs, 3600)
    mins, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{sec:02d}"
    return f"{mins:02d}:{sec:02d}"


def parse_subtitle_text(raw: str, *, source_name: str = "transcript.md") -> ParsedDocument:
    """Convert .vtt or .srt subtitle text into deduplicated [MM:SS] transcript sections."""
    lines_out: list[str] = []
    cur_ts: str | None = None
    last_text = ""

    for raw_line in raw.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("WEBVTT") or line.startswith(("Kind:", "Language:")):
            continue
        if line.isdigit():
            continue
        ts_match = _TS_LINE_RE.match(line)
        if ts_match:
            hrs = int(ts_match.group(1) or 0)
            mins = int(ts_match.group(2))
            secs = int(ts_match.group(3))
            cur_ts = _format_mmss(hrs * 3600 + mins * 60 + secs)
            continue

        cleaned = _clean_inline_text(_HTML_TAG_RE.sub("", line))
        if not cleaned or cleaned == last_text:
            continue
        last_text = cleaned
        if cur_ts:
            lines_out.append(f"[{cur_ts}] {cleaned}")
            cur_ts = None
        elif lines_out:
            lines_out[-1] = f"{lines_out[-1]} {cleaned}"
        else:
            lines_out.append(f"[00:00] {cleaned}")

    body = "\n".join(lines_out).strip() + "\n"
    return ingest_text(body, source_name=source_name)


def parse_youtube_timedtext_xml(
    xml_bytes: bytes,
    *,
    source_name: str = "youtube_transcript.md",
    segment_seconds: float = 30.0,
) -> ParsedDocument:
    """Parse YouTube classic (<text start>) or srv3 (<p t>) XML captions into [MM:SS] segments."""
    root = ET.fromstring(xml_bytes)
    entries: list[tuple[float, str]] = []

    text_nodes = root.findall(".//text")
    if text_nodes:
        for node in text_nodes:
            start = float(node.get("start") or 0.0)
            txt = _clean_inline_text("".join(node.itertext()))
            if txt:
                entries.append((start, txt))
    else:
        for node in root.findall(".//p"):
            t_raw = node.get("t")
            if t_raw is None:
                continue
            start = float(t_raw) / 1000.0
            txt = _clean_inline_text("".join(node.itertext()))
            if txt:
                entries.append((start, txt))

    blocks: list[tuple[str, list[str]]] = []
    bucket_start: float | None = None
    bucket_words: list[str] = []

    for start, txt in entries:
        if bucket_start is None:
            bucket_start = start
        if start - bucket_start >= segment_seconds and bucket_words:
            blocks.append((_format_mmss(bucket_start), bucket_words))
            bucket_start = start
            bucket_words = [txt]
        else:
            bucket_words.append(txt)

    if bucket_start is not None and bucket_words:
        blocks.append((_format_mmss(bucket_start), bucket_words))

    if not blocks:
        raise ValueError("YouTube timedtext XML contained no caption lines")

    lines = [f"[{ts}] {' '.join(words)}" for ts, words in blocks]
    return ingest_text("\n".join(lines) + "\n", source_name=source_name)


def _select_caption_track(tracks: list[dict[str, object]], preferred_lang: str) -> dict[str, object] | None:
    if not tracks:
        return None
    pref = preferred_lang.lower()

    def _rank(track: dict[str, object]) -> tuple[int, int]:
        code = str(track.get("languageCode") or "").lower()
        is_exact = 0 if code == pref else (1 if code.startswith(pref.split("-")[0]) else 2)
        is_auto = 1 if str(track.get("kind") or "").lower() == "asr" else 0
        return (is_exact, is_auto)

    return min(tracks, key=_rank)


def _fetch_tracks_via_android_player(vid: str, timeout_seconds: int) -> list[dict[str, object]]:
    """Query YouTube Android player API for non-empty captionTracks without JS evaluation."""
    payload = json.dumps(
        {
            "context": {
                "client": {"clientName": "ANDROID", "clientVersion": "20.10.38"}
            },
            "videoId": vid,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://www.youtube.com/youtubei/v1/player?prettyPrint=false",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "com.google.android.youtube/20.10.38 (Linux; U; Android 14)",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    renderer = (data.get("captions") or {}).get("playerCaptionsTracklistRenderer") or {}
    tracks = renderer.get("captionTracks") or []
    return [t for t in tracks if isinstance(t, dict)]


def fetch_youtube_transcript(
    url_or_id: str,
    *,
    lang: str = "en",
    timeout_seconds: int = 30,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ParsedDocument:
    """Fetch a timestamped YouTube caption transcript using stdlib HTTP with yt-dlp fallback."""
    vid = extract_youtube_video_id(url_or_id)
    watch_url = f"https://www.youtube.com/watch?v={vid}"
    headers = {"Accept-Language": "en-US,en;q=0.9"}
    source_name = f"youtube_{vid}.md"

    for get_tracks in (
        lambda: _fetch_tracks_via_android_player(vid, timeout_seconds),
        lambda: json.loads(
            (
                re.search(
                    r'"captionTracks":(\[.*?\])',
                    _http_get_bytes(
                        watch_url, timeout_seconds=timeout_seconds, max_retries=1, headers=headers
                    ).decode("utf-8", errors="replace"),
                )
                or type("_NoMatch", (), {"group": lambda self, _: "[]"})()
            ).group(1)
        ),
    ):
        try:
            tracks = get_tracks()
            chosen = _select_caption_track(tracks, lang)
            base_url = str((chosen or {}).get("baseUrl") or "").replace("\\u0026", "&")
            if base_url:
                cap_bytes = _http_get_bytes(
                    base_url, timeout_seconds=timeout_seconds, max_retries=1, headers=headers
                )
                if cap_bytes.strip():
                    doc = parse_youtube_timedtext_xml(cap_bytes, source_name=source_name)
                    bounded = budget_document_text(doc.raw_text, max_chars=max_chars)
                    return ingest_text(bounded, source_name=source_name)
        except Exception:
            continue

    ytdlp = shutil.which("yt-dlp")
    if ytdlp:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    ytdlp,
                    "--skip-download",
                    "--write-sub",
                    "--write-auto-sub",
                    "--sub-lang",
                    lang,
                    "--sub-format",
                    "vtt",
                    "-o",
                    str(Path(tmp) / "%(id)s.%(ext)s"),
                    watch_url,
                ],
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
            if proc.returncode == 0:
                vtts = sorted(Path(tmp).glob("*.vtt"))
                if vtts:
                    doc = parse_subtitle_text(vtts[0].read_text(encoding="utf-8"), source_name=source_name)
                    bounded = budget_document_text(doc.raw_text, max_chars=max_chars)
                    return ingest_text(bounded, source_name=source_name)

    raise RuntimeError(
        f"Could not extract captions for YouTube video {vid}. Provide a local .vtt/.txt transcript via --input."
    )


def ingest_pdf_file(
    path: str | Path,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> ParsedDocument:
    """Extract readable text from a local PDF via pdftotext (poppler) or pypdf."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    raw_text: str | None = None
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        proc = subprocess.run(
            [pdftotext, str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftotext failed on {pdf_path.name}: {proc.stderr.strip()}")
        raw_text = proc.stdout
    else:
        try:
            import pypdf  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PDF ingestion requires 'pdftotext' (poppler) or optional 'pypdf'."
            ) from exc
        reader = pypdf.PdfReader(str(pdf_path))
        raw_text = "\n\n".join((page.extract_text() or "") for page in reader.pages)

    cleaned = raw_text.replace("\f", "\n\n")
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned).strip() + "\n"
    bounded = budget_document_text(cleaned, max_chars=max_chars)
    return ingest_text(bounded, source_name=pdf_path.name)


def extract_nct_ids(text: str, *, max_ids: int = 5) -> list[str]:
    """Return unique uppercase ClinicalTrials.gov NCT identifiers detected in text."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _NCT_ID_RE.finditer(text or ""):
        cid = match.group(0).upper()
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
            if len(out) >= max_ids:
                break
    return out


def parse_clinicaltrials_study(raw_bytes: bytes, nct_id: str) -> PrimaryEvidence:
    """Parse ClinicalTrials.gov v2 study JSON into a dense PrimaryEvidence record."""
    data = json.loads(raw_bytes.decode("utf-8"))
    proto = data.get("protocolSection") or {}
    if not isinstance(proto, dict) or not proto:
        raise ValueError(f"ClinicalTrials.gov payload for {nct_id} missing protocolSection")

    ident = proto.get("identificationModule") or {}
    status_mod = proto.get("statusModule") or {}
    design_mod = proto.get("designModule") or {}
    design_info = design_mod.get("designInfo") or {}
    masking_info = design_info.get("maskingInfo") or {}
    enroll = design_mod.get("enrollmentInfo") or {}
    outcomes_mod = proto.get("outcomesModule") or {}
    sponsor_mod = proto.get("sponsorCollaboratorsModule") or {}

    canonical_id = str(ident.get("nctId") or nct_id).upper()
    brief_title = str(ident.get("briefTitle") or canonical_id).strip()
    overall_status = str(status_mod.get("overallStatus") or "UNKNOWN").strip()
    start_date = str((status_mod.get("startDateStruct") or {}).get("date") or "").strip()
    comp_date = str((status_mod.get("completionDateStruct") or {}).get("date") or "").strip()
    lead_sponsor = str((sponsor_mod.get("leadSponsor") or {}).get("name") or "ClinicalTrials.gov").strip()

    phases = ", ".join(str(p) for p in (design_mod.get("phases") or []) if p) or "N/A"
    allocation = str(design_info.get("allocation") or "N/A").strip()
    model = str(design_info.get("interventionModel") or "N/A").strip()
    masking = str(masking_info.get("masking") or "N/A").strip()
    who_masked = ", ".join(str(w) for w in (masking_info.get("whoMasked") or []) if w) or "None"
    enroll_cnt = enroll.get("count")
    enroll_type = str(enroll.get("type") or "").strip()

    prim_outcomes = outcomes_mod.get("primaryOutcomes") or []
    outcome_lines: list[str] = []
    for idx, po in enumerate(prim_outcomes[:3], 1):
        if not isinstance(po, dict):
            continue
        measure = str(po.get("measure") or "").strip()
        timeframe = str(po.get("timeFrame") or "").strip()
        desc = _clean_inline_text(str(po.get("description") or ""))
        part = f"Primary Outcome {idx}: {measure}"
        if timeframe:
            part += f" [Time Frame: {timeframe}]"
        if desc:
            part += f" — {desc}"
        outcome_lines.append(part)

    enroll_txt = f"{enroll_cnt} ({enroll_type})" if enroll_cnt is not None else "N/A"
    excerpt_parts = [
        f"Registry {canonical_id}: {brief_title}.",
        f"Status: {overall_status}; Start: {start_date or 'N/A'}; Completion: {comp_date or 'N/A'}.",
        f"Phases: {phases}; Allocation: {allocation}; Model: {model}; Masking: {masking} ({who_masked}); Enrollment: {enroll_txt}.",
        *outcome_lines,
    ]
    return PrimaryEvidence(
        id=canonical_id,
        title=brief_title,
        source=f"ClinicalTrials.gov ({lead_sponsor})",
        published_at=start_date or comp_date,
        excerpt=" ".join(p for p in excerpt_parts if p).strip(),
        url=f"https://clinicaltrials.gov/study/{canonical_id}",
    )


def fetch_clinicaltrials_evidence(
    nct_id: str,
    *,
    timeout_seconds: int = 20,
) -> PrimaryEvidence:
    """Fetch a registered study record from the ClinicalTrials.gov v2 REST API."""
    clean = nct_id.strip().upper()
    if not _NCT_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid NCT identifier {nct_id!r}; expected e.g. 'NCT03475342'")
    url = f"https://clinicaltrials.gov/api/v2/studies/{clean}"
    raw_bytes = _http_get_bytes(url, timeout_seconds=timeout_seconds, max_retries=1)
    return parse_clinicaltrials_study(raw_bytes, clean)


def auto_fetch_trial_evidence(
    document: ParsedDocument,
    *,
    max_trials: int = 5,
    timeout_seconds: int = 20,
) -> tuple[PrimaryEvidence, ...]:
    """Detect NCT trial IDs in document.raw_text and fetch ClinicalTrials.gov v2 records."""
    nct_ids = extract_nct_ids(document.raw_text, max_ids=max_trials)
    records: list[PrimaryEvidence] = []
    for nct_id in nct_ids:
        try:
            records.append(fetch_clinicaltrials_evidence(nct_id, timeout_seconds=timeout_seconds))
        except Exception:
            continue
    return tuple(records)
