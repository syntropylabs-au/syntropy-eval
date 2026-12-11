"""Deterministic document ingestion and section/transcript segmentation."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .models import DocumentSection, ParsedDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
TIMESTAMP_RE = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s*(.*)$")


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _flush_section(
    sections: list[DocumentSection],
    *,
    heading: str,
    timestamp: str | None,
    lines: list[str],
    start_char: int,
    end_char: int,
) -> None:
    content = "\n".join(lines).strip()
    if not content and not heading:
        return
    sections.append(
        DocumentSection(
            index=len(sections),
            heading=heading or f"Segment {len(sections) + 1}",
            timestamp=timestamp,
            content=content,
            start_char=start_char,
            end_char=end_char,
        )
    )


def ingest_text(raw_text: str, source_name: str = "<memory>") -> ParsedDocument:
    """Parse Markdown sections or timestamped transcript lines with offsets."""
    normalized_raw = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    digest = sha256_text(normalized_raw)
    lines = normalized_raw.split("\n")

    timestamp_lines = sum(1 for ln in lines if TIMESTAMP_RE.match(ln.strip()))
    heading_lines = sum(1 for ln in lines if HEADING_RE.match(ln.strip()))

    sections: list[DocumentSection] = []
    if timestamp_lines >= 2 and timestamp_lines >= heading_lines:
        format_kind = "transcript"
    elif heading_lines >= 1:
        format_kind = "markdown"
    else:
        format_kind = "plain_text"

    offset = 0
    cur_heading = "Document"
    cur_ts: str | None = None
    cur_lines: list[str] = []
    cur_start = 0

    for line in lines:
        line_len = len(line) + 1
        stripped = line.strip()
        if format_kind == "transcript":
            ts_match = TIMESTAMP_RE.match(stripped)
            if ts_match:
                if cur_lines:
                    _flush_section(
                        sections,
                        heading=cur_heading,
                        timestamp=cur_ts,
                        lines=cur_lines,
                        start_char=cur_start,
                        end_char=max(cur_start, offset - 1),
                    )
                cur_ts = ts_match.group(1)
                cur_heading = f"Timestamp {cur_ts}"
                cur_lines = [ts_match.group(2)] if ts_match.group(2) else []
                cur_start = offset
                offset += line_len
                continue
        elif format_kind == "markdown":
            h_match = HEADING_RE.match(stripped)
            if h_match:
                if cur_lines:
                    _flush_section(
                        sections,
                        heading=cur_heading,
                        timestamp=None,
                        lines=cur_lines,
                        start_char=cur_start,
                        end_char=max(cur_start, offset - 1),
                    )
                cur_heading = h_match.group(2).strip()
                cur_ts = None
                cur_lines = []
                cur_start = offset
                offset += line_len
                continue

        if not cur_lines and not stripped and not sections:
            cur_start = offset + line_len
        else:
            cur_lines.append(line)
        offset += line_len

    if cur_lines or (format_kind == "markdown" and cur_heading != "Document"):
        _flush_section(
            sections,
            heading=cur_heading,
            timestamp=cur_ts,
            lines=cur_lines,
            start_char=cur_start,
            end_char=len(normalized_raw),
        )

    if not sections and normalized_raw.strip():
        sections.append(
            DocumentSection(
                index=0,
                heading="Document",
                timestamp=None,
                content=normalized_raw.strip(),
                start_char=0,
                end_char=len(normalized_raw),
            )
        )

    return ParsedDocument(
        source_name=source_name,
        format_kind=format_kind,
        raw_text=normalized_raw,
        sha256=digest,
        sections=tuple(sections),
    )


def ingest_file(path: str | Path) -> ParsedDocument:
    """Read UTF-8 text from disk and segment it deterministically."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    return ingest_text(raw, source_name=file_path.name)
