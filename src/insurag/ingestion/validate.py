"""Validate chunk records against the shared chunk contract (src/insurag/ingestion/README.md).

Plain Python so it has no dependencies. The same rules can be wrapped in a Pydantic model later.

    python -m insurag.ingestion.validate data/processed/chunks/corpus_chunks.jsonl --freeze data/corpus_freeze.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

REQUIRED_FIELDS = ["chunk_id", "source_id", "source_title", "source_type", "document_version",
                   "corpus_freeze_id", "location", "chunk_index", "text", "metadata"]
# "Controlled category such as ..." in the contract: extend this set when the team adds a category.
SOURCE_TYPES = {"product_primer", "faq", "law", "philhealth_benefit", "philhealth_case_rate"}
RECORD_LOCATORS = ("record_id", "section", "url_fragment")


def _nonempty_str(v) -> bool:
    return isinstance(v, str) and v.strip() != ""


def check_location(loc) -> list[str]:
    """A location must match one of the three shapes in the contract."""
    if not isinstance(loc, dict):
        return ["location must be an object"]
    if "page_start" in loc or "page_end" in loc:
        ps, pe = loc.get("page_start"), loc.get("page_end")
        if not (isinstance(ps, int) and isinstance(pe, int) and not isinstance(ps, bool) and not isinstance(pe, bool)):
            return ["page_start and page_end must both be integers"]
        if ps < 1 or pe < ps:
            return [f"invalid page range {ps}-{pe}"]
        return []
    if "category" in loc or "question_id" in loc:
        if _nonempty_str(loc.get("category")) and _nonempty_str(loc.get("question_id")):
            return []
        return ["FAQ location needs non-empty category and question_id"]
    if any(_nonempty_str(loc.get(k)) for k in RECORD_LOCATORS):
        return []
    return ["location has none of: page_start/page_end, category/question_id, record_id/section/url_fragment"]


def check_chunk(rec: dict) -> list[str]:
    """Errors for one record (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(rec, dict):
        return ["record is not an object"]
    for f in REQUIRED_FIELDS:
        if f not in rec:
            errs.append(f"missing field: {f}")
    extra = sorted(set(rec) - set(REQUIRED_FIELDS))
    if extra:
        errs.append(f"unexpected field(s): {extra} (change the contract with Jansen first)")
    if errs and any(e.startswith("missing") for e in errs):
        return errs
    for f in ("chunk_id", "source_id", "source_title", "source_type", "corpus_freeze_id"):
        if not _nonempty_str(rec[f]):
            errs.append(f"{f} must be a non-empty string")
    if _nonempty_str(rec["source_type"]) and rec["source_type"] not in SOURCE_TYPES:
        errs.append(f"unknown source_type {rec['source_type']!r}; add it to SOURCE_TYPES if intended")
    if rec["document_version"] is not None and not _nonempty_str(rec["document_version"]):
        errs.append("document_version must be a non-empty string or null")
    ci = rec["chunk_index"]
    if not isinstance(ci, int) or isinstance(ci, bool) or ci < 0:
        errs.append("chunk_index must be a non-negative integer")
    elif _nonempty_str(rec["chunk_id"]) and _nonempty_str(rec["source_id"]):
        if not rec["chunk_id"].startswith(rec["source_id"] + "-"):
            errs.append("chunk_id must start with source_id")
        if not rec["chunk_id"].endswith(f"-c{ci:03d}"):
            errs.append(f"chunk_id must end with -c{ci:03d} to match chunk_index")
    if not _nonempty_str(rec["text"]):
        errs.append("text is empty")
    if not isinstance(rec["metadata"], dict):
        errs.append("metadata must be an object")
    errs += check_location(rec["location"])
    return errs


def validate_file(path, expected_freeze_id: Optional[str] = None,
                  page_counts: Optional[dict[str, int]] = None,
                  max_tokens: Optional[int] = None,
                  count_tokens: Optional[Callable[[str], int]] = None) -> dict:
    """Validate a JSONL file. Returns {"n", "errors", "warnings"}; errors are (line, chunk_id, message)."""
    errors: list[tuple] = []
    warnings: list[tuple] = []
    seen_ids: dict[str, int] = {}
    per_source: dict[str, list[tuple[int, int]]] = defaultdict(list)
    texts: dict[tuple, int] = {}
    freeze_ids = Counter()
    n = 0
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append((lineno, None, f"invalid JSON: {e}"))
            continue
        n += 1
        cid = rec.get("chunk_id") if isinstance(rec, dict) else None
        for e in check_chunk(rec):
            errors.append((lineno, cid, e))
        if not isinstance(rec, dict):
            continue
        if cid in seen_ids:
            errors.append((lineno, cid, f"duplicate chunk_id (first seen on line {seen_ids[cid]})"))
        elif cid:
            seen_ids[cid] = lineno
        freeze_ids[rec.get("corpus_freeze_id")] += 1
        if isinstance(rec.get("chunk_index"), int):
            per_source[rec.get("source_id")].append((lineno, rec["chunk_index"]))
        if page_counts and isinstance(rec.get("location"), dict) and "page_end" in rec["location"]:
            total = page_counts.get(rec.get("source_id"))
            if total is not None and isinstance(rec["location"]["page_end"], int) and rec["location"]["page_end"] > total:
                errors.append((lineno, cid, f"page_end {rec['location']['page_end']} exceeds the source's {total} pages"))
        if count_tokens and max_tokens and _nonempty_str(rec.get("text")):
            t = count_tokens(rec["text"])
            if t > max_tokens:
                warnings.append((lineno, cid, f"{t} tokens exceeds the {max_tokens}-token target"))
        key = (rec.get("source_id"), re.sub(r"\s+", " ", str(rec.get("text", ""))).strip().lower())
        if key[1]:
            if key in texts:
                warnings.append((lineno, cid, f"same text as line {texts[key]}"))
            else:
                texts[key] = lineno
    for src, items in per_source.items():
        idx = [i for _, i in items]
        if idx != list(range(len(idx))):
            errors.append((items[0][0], None, f"chunk_index for source {src!r} is not 0..{len(idx) - 1} in file order"))
    if len(freeze_ids) > 1:
        errors.append((0, None, f"more than one corpus_freeze_id in the file: {dict(freeze_ids)}"))
    if expected_freeze_id and freeze_ids and set(freeze_ids) != {expected_freeze_id}:
        errors.append((0, None, f"corpus_freeze_id {dict(freeze_ids)} does not match expected {expected_freeze_id!r}"))
    return {"n": n, "errors": errors, "warnings": warnings}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chunks")
    ap.add_argument("--freeze", help="path to data/corpus_freeze.json (checks the freeze ID)")
    args = ap.parse_args(argv)
    from .faq import load_freeze_id  # local import keeps this module dependency-free
    expected = load_freeze_id(args.freeze) if args.freeze else None
    rep = validate_file(args.chunks, expected_freeze_id=expected)
    print(f"{rep['n']} chunks, {len(rep['errors'])} error(s), {len(rep['warnings'])} warning(s)")
    for ln, cid, msg in rep["errors"][:50]:
        print(f"  ERROR line {ln} {cid or ''}: {msg}")
    for ln, cid, msg in rep["warnings"][:50]:
        print(f"  warn  line {ln} {cid or ''}: {msg}")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
