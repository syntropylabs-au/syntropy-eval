"""Strict YAML rubric loader and schema validator (zero required dependencies)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import ALLOWED_DOMAINS, CHECK_TYPES, RubricCriterion, RubricPack

try:
    import yaml as _pyyaml  # type: ignore
except ImportError:  # pragma: no cover
    _pyyaml = None

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse clean YAML subset (mappings, lists of scalars, lists of mappings)."""
    raw_lines: list[tuple[int, str]] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        cleaned = _strip_comment(raw).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        raw_lines.append((indent, cleaned.strip()))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(raw_lines):
            return {}, idx
        indent, content = raw_lines[idx]
        if content.startswith("- "):
            items: list[Any] = []
            while idx < len(raw_lines):
                cur_indent, cur_content = raw_lines[idx]
                if cur_indent < min_indent or not cur_content.startswith("- "):
                    break
                rest = cur_content[2:].strip()
                if ":" in rest and not (rest.startswith('"') or rest.startswith("'")):
                    key, _, vpart = rest.partition(":")
                    item_dict: dict[str, Any] = {}
                    idx += 1
                    if vpart.strip():
                        item_dict[key.strip()] = _parse_scalar(vpart)
                    else:
                        nested, idx = parse_block(idx, cur_indent + 2)
                        item_dict[key.strip()] = nested
                    if idx < len(raw_lines) and raw_lines[idx][0] > cur_indent:
                        tail, idx = parse_block(idx, cur_indent + 2)
                        if isinstance(tail, dict):
                            item_dict.update(tail)
                    items.append(item_dict)
                else:
                    items.append(_parse_scalar(rest))
                    idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(raw_lines):
            cur_indent, cur_content = raw_lines[idx]
            if cur_indent < min_indent or cur_content.startswith("- "):
                break
            if ":" not in cur_content:
                raise ValueError(f"Expected 'key: value' near: {cur_content!r}")
            key, _, vpart = cur_content.partition(":")
            k = key.strip()
            v = vpart.strip()
            idx += 1
            if v:
                mapping[k] = _parse_scalar(v)
            else:
                if idx < len(raw_lines) and raw_lines[idx][0] >= cur_indent:
                    if raw_lines[idx][0] == cur_indent and not raw_lines[idx][1].startswith("- "):
                        mapping[k] = None
                    else:
                        nested, idx = parse_block(idx, raw_lines[idx][0])
                        mapping[k] = nested
                else:
                    mapping[k] = None
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    if not isinstance(parsed, dict):
        raise ValueError("Rubric root must be a YAML mapping")
    return parsed


def parse_yaml_mapping(text: str) -> dict[str, Any]:
    """Parse YAML rubric text via PyYAML if installed, else stdlib subset parser."""
    if _pyyaml is not None:
        loaded = _pyyaml.safe_load(text)
        if not isinstance(loaded, dict):
            raise ValueError("Rubric root must be a YAML mapping")
        return loaded
    return _parse_simple_yaml(text)


def validate_rubric(data: dict[str, Any]) -> RubricPack:
    """Validate rubric dictionary and construct typed RubricPack."""
    required_top = ("id", "version", "domain", "title", "description", "criteria")
    for key in required_top:
        if key not in data or data[key] in (None, ""):
            raise ValueError(f"Missing required rubric key: {key}")

    rubric_id = str(data["id"]).strip()
    if not _ID_RE.match(rubric_id):
        raise ValueError(f"Invalid rubric id: {rubric_id!r}")

    domain = str(data["domain"]).strip()
    if domain not in ALLOWED_DOMAINS:
        raise ValueError(f"Unsupported rubric domain {domain!r}; expected one of {ALLOWED_DOMAINS}")

    raw_criteria = data["criteria"]
    if not isinstance(raw_criteria, list) or not raw_criteria:
        raise ValueError("Rubric 'criteria' must be a non-empty list")

    seen_ids: set[str] = set()
    criteria: list[RubricCriterion] = []
    total_weight = 0.0
    for idx, item in enumerate(raw_criteria):
        if not isinstance(item, dict):
            raise ValueError(f"Criterion at index {idx} must be a mapping")
        for ck in ("id", "title", "weight", "check_type", "requires_primary_evidence", "description"):
            if ck not in item:
                raise ValueError(f"Criterion {idx} missing required key: {ck}")

        cid = str(item["id"]).strip()
        if not _ID_RE.match(cid):
            raise ValueError(f"Invalid criterion id: {cid!r}")
        if cid in seen_ids:
            raise ValueError(f"Duplicate criterion id: {cid!r}")
        seen_ids.add(cid)

        weight = float(item["weight"])
        if weight <= 0:
            raise ValueError(f"Criterion {cid!r} weight must be > 0, got {weight}")
        total_weight += weight

        check_type = str(item["check_type"]).strip()
        if check_type not in CHECK_TYPES:
            raise ValueError(f"Criterion {cid!r} invalid check_type {check_type!r}")

        req_ev = bool(item["requires_primary_evidence"])
        guidance_raw = item.get("guidance") or []
        if not isinstance(guidance_raw, list):
            raise ValueError(f"Criterion {cid!r} guidance must be a list of strings")

        criteria.append(
            RubricCriterion(
                id=cid,
                title=str(item["title"]).strip(),
                weight=weight,
                check_type=check_type,
                requires_primary_evidence=req_ev,
                description=str(item["description"]).strip(),
                guidance=tuple(str(g).strip() for g in guidance_raw if str(g).strip()),
            )
        )

    if total_weight <= 0:
        raise ValueError("Total rubric weight must be > 0")

    return RubricPack(
        id=rubric_id,
        version=str(data["version"]).strip(),
        domain=domain,
        title=str(data["title"]).strip(),
        description=str(data["description"]).strip(),
        criteria=tuple(criteria),
    )


def load_rubric(path: str | Path) -> RubricPack:
    """Load and validate a YAML rubric file from disk."""
    raw = Path(path).read_text(encoding="utf-8")
    data = parse_yaml_mapping(raw)
    return validate_rubric(data)
