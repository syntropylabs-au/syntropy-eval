"""Deterministic verbatim quote-grounding, numeric audit, and MU uncertainty gate."""

from __future__ import annotations

import re

from .models import (
    ClaimAudit,
    ParsedDocument,
    PrimaryEvidence,
    RawClaimFinding,
    RubricCriterion,
    VERDICTS,
)

MIN_QUOTE_NORMALIZED_CHARS = 12

_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2009": " ",
        "\u202f": " ",
    }
)

_INLINE_TS_RE = re.compile(r"\[\d{1,2}:\d{2}(?::\d{2})?\]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_WS_RE = re.compile(r"\s+")
_NUM_TOKEN_RE = re.compile(
    r"(?:p\s*[<>=]\s*0?\.\d+|\$\s*\d[\d,]*(?:\.\d+)?\s*[BMKbmk]?|\b\d[\d,]*(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s*[x×]\b|\bn\s*=\s*\d+|\b\d[\d,]*(?:\.\d+)?)"
)
_NUMERIC_CORE_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize_with_index_map(text: str) -> tuple[str, list[int]]:
    """Normalize text for verbatim matching while mapping each char back to raw index."""
    cleaned_chars: list[str] = []
    index_map: list[int] = []

    raw = text
    skip_mask = [False] * len(raw)
    for match in _INLINE_TS_RE.finditer(raw):
        for i in range(match.start(), match.end()):
            skip_mask[i] = True

    in_space = True
    i = 0
    while i < len(raw):
        if skip_mask[i]:
            if not in_space:
                cleaned_chars.append(" ")
                index_map.append(i)
                in_space = True
            i += 1
            continue

        ch = raw[i].translate(_TRANSLATION)
        if ch == "\u00b7" and i > 0 and i + 1 < len(raw) and raw[i - 1].isdigit() and raw[i + 1].isdigit():
            ch = "."
        if ch in ("*", "`", "_"):
            i += 1
            continue
        if ch.isspace():
            if not in_space:
                cleaned_chars.append(" ")
                index_map.append(i)
                in_space = True
        else:
            cleaned_chars.append(ch.lower())
            index_map.append(i)
            in_space = False
        i += 1

    if cleaned_chars and cleaned_chars[-1] == " ":
        cleaned_chars.pop()
        index_map.pop()

    return "".join(cleaned_chars), index_map


def normalize_for_match(text: str) -> str:
    """Normalize text consistently for verbatim quote lookup."""
    text_no_links = _MD_LINK_RE.sub(r"\1", text)
    norm, _ = normalize_with_index_map(text_no_links)
    return _WS_RE.sub(" ", norm).strip()


def locate_verbatim_quote(quote: str, source_text: str) -> tuple[bool, int | None, int | None]:
    """Return (matched, start_char, end_char) in source_text using normalized verbatim match."""
    norm_quote = normalize_for_match(quote)
    if len(norm_quote) < MIN_QUOTE_NORMALIZED_CHARS:
        return False, None, None

    norm_source, idx_map = normalize_with_index_map(source_text)
    pos = norm_source.find(norm_quote)
    if pos < 0:
        return False, None, None

    raw_start = idx_map[pos]
    last_norm_idx = pos + len(norm_quote) - 1
    raw_end = idx_map[last_norm_idx] + 1
    return True, raw_start, raw_end


_SCI_MUL_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*[x×]\s*10\^([+-]?\d+)\b")
_SCI_POW_RE = re.compile(r"\b10\^([+-]?\d+)\b")
_SCI_EXP_RE = re.compile(r"\b(\d+(?:\.\d+)?)e([+-]?\d+)\b")


def _canon_num_str(raw: str) -> str:
    return raw.rstrip("0").rstrip(".") if "." in raw else raw


def extract_significant_numbers(text: str) -> set[str]:
    """Extract normalized quantitative figures that require grounding in source/evidence."""
    norm = re.sub(r"(?<=\d)\u00b7(?=\d)", ".", text.translate(_TRANSLATION)).lower()
    norm = _INLINE_TS_RE.sub(" ", norm)
    while True:
        merged = re.sub(r"\b(\d{1,3}(?:\d{3})*) (\d{3})\b", r"\1\2", norm)
        if merged == norm:
            break
        norm = merged
    found: set[str] = set()

    def _absorb_mul(match: re.Match[str]) -> str:
        coeff = _canon_num_str(match.group(1))
        exp = str(int(match.group(2)))
        found.add(f"sci:{coeff}e{exp}")
        return " "

    def _absorb_pow(match: re.Match[str]) -> str:
        exp = str(int(match.group(1)))
        found.add(f"sci:1e{exp}")
        return " "

    def _absorb_exp(match: re.Match[str]) -> str:
        coeff = _canon_num_str(match.group(1))
        exp = str(int(match.group(2)))
        found.add(f"sci:{coeff}e{exp}")
        return " "

    norm = _SCI_MUL_RE.sub(_absorb_mul, norm)
    norm = _SCI_POW_RE.sub(_absorb_pow, norm)
    norm = _SCI_EXP_RE.sub(_absorb_exp, norm)

    for match in _NUM_TOKEN_RE.finditer(norm):
        token = match.group(0).replace(",", "").strip()
        is_special = any(sig in token for sig in ("%", "$", "p", "n=", "n =", "x", "×", "."))
        for num in _NUMERIC_CORE_RE.findall(token):
            val = float(num)
            if is_special or val >= 10.0:
                found.add(_canon_num_str(num))
    return found


def verify_claim(
    finding: RawClaimFinding,
    document: ParsedDocument,
    criterion: RubricCriterion | None,
    evidence_lookup: dict[str, PrimaryEvidence],
) -> ClaimAudit:
    """Run deterministic verbatim quote, numeric grounding, and MU enforcement checks."""
    verdict = finding.proposed_verdict if finding.proposed_verdict in VERDICTS else "mu_unresolved"
    quote_ok, q_start, q_end = locate_verbatim_quote(finding.source_quote, document.raw_text)

    quarantined = False
    quarantine_reason: str | None = None

    if not quote_ok:
        quarantined = True
        quarantine_reason = "quote_not_found_in_source"

    cited_evidence_texts: list[str] = []
    cited_evidence_excerpts: list[str] = []
    for ev_id in finding.evidence_ids:
        ev = evidence_lookup.get(ev_id)
        if ev is not None:
            cited_evidence_texts.append(
                f"{ev.title}\n{ev.source}\n{ev.published_at}\n{ev.excerpt}"
            )
            if ev.excerpt:
                cited_evidence_excerpts.append(ev.excerpt)

    requires_ev = bool(criterion and criterion.requires_primary_evidence)
    has_ev_quote = bool(finding.evidence_quote.strip())
    evidence_ok = True
    if requires_ev and not has_ev_quote:
        evidence_ok = False
    if has_ev_quote:
        if not cited_evidence_excerpts:
            evidence_ok = False
        else:
            evidence_ok = any(
                locate_verbatim_quote(finding.evidence_quote, excerpt)[0]
                for excerpt in cited_evidence_excerpts
            )
        if not quarantined and not evidence_ok:
            quarantined = True
            quarantine_reason = "evidence_quote_not_found"

    if not quarantined:
        cited_nums = extract_significant_numbers(finding.claim_text) | extract_significant_numbers(
            finding.rationale
        )
        grounded_pool = extract_significant_numbers(document.raw_text) | extract_significant_numbers(
            "\n".join(cited_evidence_texts)
        )
        missing_nums = sorted(cited_nums - grounded_pool)
        if missing_nums:
            quarantined = True
            quarantine_reason = f"ungrounded_numeric_figure:{','.join(missing_nums)}"

    mu_enforced = False
    effective_verdict = verdict
    has_missing_fields = len(finding.missing_evidence_fields) > 0
    lacks_required_ev = requires_ev and (len(cited_evidence_texts) == 0 or not has_ev_quote)

    if not quarantined and (has_missing_fields or lacks_required_ev):
        if effective_verdict in ("supported", "contradicted", "partially_supported"):
            mu_enforced = True
            effective_verdict = "mu_unresolved"

    clamped_score = max(0.0, min(10.0, float(finding.score)))
    if quarantined:
        clamped_score = 0.0

    return ClaimAudit(
        claim_id=finding.claim_id,
        criterion_id=finding.criterion_id,
        claim_text=finding.claim_text,
        source_quote=finding.source_quote,
        proposed_verdict=finding.proposed_verdict,
        effective_verdict=effective_verdict,
        rationale=finding.rationale,
        score=clamped_score,
        quote_verified=quote_ok,
        quote_start=q_start,
        quote_end=q_end,
        evidence_ids=tuple(finding.evidence_ids),
        evidence_quote=finding.evidence_quote,
        evidence_verified=evidence_ok,
        missing_evidence_fields=tuple(finding.missing_evidence_fields),
        mu_enforced=mu_enforced,
        quarantined=quarantined,
        quarantine_reason=quarantine_reason,
    )
