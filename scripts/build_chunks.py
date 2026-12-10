"""Build the chunk files and validate them, in one command.

    python scripts/build_chunks.py            # rebuild all chunks + validate
    python scripts/build_chunks.py --test     # ...and run tests/test_ingestion.py too

Works from any folder and needs no PYTHONPATH. It rebuilds the frozen FAQ, primer, law, and PhilHealth
corpus, validates each JSONL file, and writes a token-aware build manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.ingestion.faq import build_faq_chunks, load_freeze_id, write_jsonl as write_faq_jsonl  # noqa: E402
from insurag.ingestion.primer import build_primer_chunks, write_jsonl as write_primer_jsonl  # noqa: E402
from insurag.ingestion.law import build_law_chunks, build_pdf_page_chunks, write_jsonl as write_law_jsonl  # noqa: E402
from insurag.ingestion.philhealth import build_case_rate_chunks, build_benefit_chunks, write_jsonl as write_philhealth_jsonl  # noqa: E402
from insurag.ingestion.validate import validate_file  # noqa: E402
from insurag.ingestion.chunking import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_REVISION, MAX_EMBEDDING_TOKENS, load_tokenizer, token_count,
    max_safe_chunk_size,
)

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__"}


def find_freeze_file(root: Path) -> Path:
    for rel in ("data/corpus_freeze.json", "corpus_freeze.json", "data/processed/corpus_freeze.json"):
        if (root / rel).is_file():
            return root / rel
    for p in root.rglob("corpus_freeze.json"):
        if not SKIP_DIRS & set(p.parts):
            return p
    raise FileNotFoundError("corpus_freeze.json not found under " + str(root) + ". Pass --freeze <path>.")


def check_frozen_input(freeze_path: Path, file_path: Path, root: Path) -> str:
    """Compare a file's SHA-256 with the freeze inventory. Returns a status message; raises on a mismatch.

    Git on Windows can turn LF into CRLF, which changes the hash, so the LF-normalized hash is accepted too.
    """
    inventory = {e["path"]: e["sha256"] for e in json.loads(freeze_path.read_text(encoding="utf-8")).get("file_inventory", [])}
    rel = file_path.resolve().relative_to(root).as_posix()
    expected = inventory.get(rel)
    if expected is None:
        return f"{rel}: not listed in the freeze inventory (hash not checked)"
    raw = file_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return f"{rel}: matches the frozen checksum"
    if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == expected:
        return f"{rel}: matches the frozen checksum after line-ending normalization (CRLF/LF)"
    raise ValueError(f"{rel} does not match the frozen checksum. The frozen source was changed; "
                     "see change_policy in corpus_freeze.json. Use --skip-hash-check only on purpose.")


def step_faq(root: Path, freeze_id: str, out_dir: Path, freeze_path: Path, skip_hash: bool, tokenizer, size: int, overlap: int) -> Path:
    faqs = root / "data" / "processed" / "faqs.json"
    if not faqs.is_file():
        raise FileNotFoundError(f"{faqs} not found (the file is named faqs.json, with an s)")
    if not skip_hash:
        print("  " + check_frozen_input(freeze_path, faqs, root))
    chunks = build_faq_chunks(faqs, freeze_id, tokenizer=tokenizer, chunk_size=size)
    out = out_dir / "faq_chunks.jsonl"
    write_faq_jsonl(chunks, out)
    print(f"  wrote {len(chunks)} FAQ chunks to {out.relative_to(root).as_posix()}")
    return out


def step_primers(root: Path, freeze_id: str, out_dir: Path, freeze_path: Path, skip_hash: bool, tokenizer, size: int, overlap: int, exclusions: list[dict]) -> list[Path]:
    primer_names = (
        "abundance_primer",
        "global_care_primer",
        "iprotect_primer",
        "wealth_assure_plus_primer",
    )
    outputs = []
    for source_id in primer_names:
        primer = root / "data" / "processed" / "corpus" / "pdf" / f"{source_id}.json"
        if not primer.is_file():
            raise FileNotFoundError(f"{primer} not found")
        if not skip_hash:
            print("  " + check_frozen_input(freeze_path, primer, root))
        chunks = build_primer_chunks(primer, freeze_id, tokenizer=tokenizer, chunk_size=size, overlap=overlap, exclusions=exclusions)
        out = out_dir / f"{source_id}_chunks.jsonl"
        write_primer_jsonl(chunks, out)
        print(f"  wrote {len(chunks)} {source_id} chunks to {out.relative_to(root).as_posix()}")
        outputs.append(out)
    return outputs


def step_laws(root: Path, freeze_id: str, out_dir: Path, freeze_path: Path, skip_hash: bool, tokenizer, size: int, overlap: int, exclusions: list[dict]) -> list[Path]:
    law_names = ("ra_10607", "ra_11223_text_copy", "ra_11765")
    outputs = []
    for source_id in law_names:
        record = root / "data" / "processed" / "corpus" / "pdf" / f"{source_id}.json"
        if not record.is_file():
            raise FileNotFoundError(f"{record} not found")
        if not skip_hash:
            print("  " + check_frozen_input(freeze_path, record, root))
        chunks = build_law_chunks(record, freeze_id, tokenizer=tokenizer, chunk_size=size, overlap=overlap, exclusions=exclusions)
        out = out_dir / f"{source_id}_chunks.jsonl"
        write_law_jsonl(chunks, out)
        print(f"  wrote {len(chunks)} {source_id} chunks to {out.relative_to(root).as_posix()}")
        outputs.append(out)
    return outputs


def step_philhealth(root: Path, freeze_id: str, out_dir: Path, freeze_path: Path, skip_hash: bool, tokenizer, size: int, overlap: int, exclusions: list[dict]) -> list[Path]:
    outputs = []

    case_record = root / "data" / "raw" / "philhealth" / "case_rates.json"
    if not case_record.is_file():
        raise FileNotFoundError(f"{case_record} not found")
    if not skip_hash:
        print("  " + check_frozen_input(freeze_path, case_record, root))
    case_chunks = build_case_rate_chunks(case_record, freeze_id, tokenizer=tokenizer, chunk_size=size)
    case_out = out_dir / "philhealth_case_rates_chunks.jsonl"
    write_philhealth_jsonl(case_chunks, case_out)
    print(f"  wrote {len(case_chunks)} PhilHealth case-rate chunks to {case_out.relative_to(root).as_posix()}")
    outputs.append(case_out)

    benefit_record = root / "data" / "processed" / "corpus" / "html" / "philhealth_benefits_page.json"
    if not benefit_record.is_file():
        raise FileNotFoundError(f"{benefit_record} not found")
    if not skip_hash:
        print("  " + check_frozen_input(freeze_path, benefit_record, root))
    benefit_chunks = build_benefit_chunks(benefit_record, freeze_id, tokenizer=tokenizer, chunk_size=size, overlap=overlap, exclusions=exclusions)
    benefit_out = out_dir / "philhealth_benefits_chunks.jsonl"
    write_philhealth_jsonl(benefit_chunks, benefit_out)
    print(f"  wrote {len(benefit_chunks)} PhilHealth benefit chunks to {benefit_out.relative_to(root).as_posix()}")
    outputs.append(benefit_out)

    for number in ("0013", "0014", "0015", "0016", "0017", "0018", "0019", "0020", "0022"):
        source_id = f"philhealth_circular_2026_{number}"
        circular = root / "data" / "processed" / "corpus" / "pdf" / f"{source_id}.json"
        if not circular.is_file():
            raise FileNotFoundError(f"{circular} not found")
        if not skip_hash:
            print("  " + check_frozen_input(freeze_path, circular, root))
        chunks = build_pdf_page_chunks(circular, freeze_id, "philhealth_benefit", tokenizer=tokenizer, chunk_size=size, overlap=overlap, exclusions=exclusions)
        out = out_dir / f"{source_id}_chunks.jsonl"
        write_law_jsonl(chunks, out)
        print(f"  wrote {len(chunks)} {source_id} chunks to {out.relative_to(root).as_posix()}")
        outputs.append(out)

    return outputs


# Add new steps here as other source types are implemented.
STEPS = [("FAQ", step_faq), ("PRIMERS", step_primers), ("LAWS", step_laws), ("PHILHEALTH", step_philhealth)]


def summarize_chunks(path: Path, tokenizer) -> dict:
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    lengths = [token_count(chunk["text"], tokenizer) for chunk in chunks]
    source_lengths: dict[str, list[int]] = defaultdict(list)
    for chunk, length in zip(chunks, lengths):
        source_lengths[chunk["source_id"]].append(length)
    return {
        "total_chunks": len(chunks),
        "chunks_per_source_type": dict(sorted(Counter(c["source_type"] for c in chunks).items())),
        "average_token_count": round(sum(lengths) / len(lengths), 2) if lengths else 0,
        "maximum_token_count": max(lengths, default=0),
        "chunks_at_or_over_limit": sum(1 for length in lengths if length >= MAX_EMBEDDING_TOKENS),
        "flagged_chunks": sum(1 for c in chunks if c.get("metadata", {}).get("extraction_status") not in {"extracted", "structured_json"}),
        "excluded_content_count": 0,
        "sources_at_or_over_limit": [
            {"source_id": source_id, "chunks_at_or_over_limit": sum(length >= MAX_EMBEDDING_TOKENS for length in source_tokens),
             "maximum_token_count": max(source_tokens)}
            for source_id, source_tokens in sorted(source_lengths.items())
            if any(length >= MAX_EMBEDDING_TOKENS for length in source_tokens)
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path, help="path to corpus_freeze.json (default: search the repo)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "chunks")
    ap.add_argument("--skip-hash-check", action="store_true", help="do not compare inputs with the frozen checksums")
    ap.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="maximum text tokens per chunk (must be below 512)")
    ap.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="target overlap in tokens")
    ap.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL, help="embedding model whose tokenizer defines chunk size")
    ap.add_argument("--revision", default=DEFAULT_EMBEDDING_REVISION, help="pinned embedding model revision")
    ap.add_argument("--local-files-only", action="store_true", help="do not download a tokenizer")
    ap.add_argument("--test", action="store_true", help="also run tests/test_ingestion.py with pytest")
    args = ap.parse_args(argv)

    if not 1 <= args.chunk_size < MAX_EMBEDDING_TOKENS or not 0 <= args.overlap < args.chunk_size:
        ap.error(f"chunk size must be 1..{MAX_EMBEDDING_TOKENS - 1} and overlap must be smaller than chunk size")

    freeze_path = (args.freeze or find_freeze_file(ROOT)).resolve()
    freeze_id = load_freeze_id(freeze_path)
    tokenizer = load_tokenizer(args.model, revision=args.revision, local_files_only=args.local_files_only)
    if args.chunk_size > max_safe_chunk_size(tokenizer):
        ap.error(f"--chunk-size cannot exceed {max_safe_chunk_size(tokenizer)} for this embedding tokenizer and 512-token limit")
    print(f"freeze file: {freeze_path}\nfreeze id:   {freeze_id}")

    combined = args.out_dir / "corpus_chunks.jsonl"
    manifest_path = args.out_dir / "chunking_manifest.json"
    before = summarize_chunks(combined, tokenizer) if combined.exists() else None
    if manifest_path.exists():
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior_manifest.get("before") is not None:
            before = prior_manifest["before"]
    exclusions: list[dict] = []

    status = 0
    build_outputs = []
    for name, step in STEPS:
        print(f"[{name}]")
        if name in {"PRIMERS", "LAWS", "PHILHEALTH"}:
            result = step(ROOT, freeze_id, args.out_dir, freeze_path, args.skip_hash_check, tokenizer, args.chunk_size, args.overlap, exclusions)
        else:
            result = step(ROOT, freeze_id, args.out_dir, freeze_path, args.skip_hash_check, tokenizer, args.chunk_size, args.overlap)
        outputs = result if isinstance(result, list) else [result]
        build_outputs.extend(outputs)
        for out in outputs:
            rep = validate_file(out, expected_freeze_id=freeze_id)
            print(f"  validate {out.name}: {rep['n']} chunks, {len(rep['errors'])} error(s), {len(rep['warnings'])} warning(s)")
            for ln, cid, msg in rep["errors"][:20]:
                print(f"    ERROR line {ln} {cid or ''}: {msg}")
            for ln, cid, msg in rep["warnings"][:20]:
                print(f"    warn  line {ln} {cid or ''}: {msg}")
            status |= 1 if rep["errors"] else 0

    with combined.open("w", encoding="utf-8") as destination:
        for out in build_outputs:
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    destination.write(line + "\n")
    combined_rep = validate_file(combined, expected_freeze_id=freeze_id)
    print(f"  combined: {combined_rep['n']} chunks at {combined.relative_to(ROOT).as_posix()}, "
          f"{len(combined_rep['errors'])} error(s), {len(combined_rep['warnings'])} warning(s)")
    for ln, cid, msg in combined_rep["errors"][:20]:
        print(f"    ERROR line {ln} {cid or ''}: {msg}")
    for ln, cid, msg in combined_rep["warnings"][:20]:
        print(f"    warn  line {ln} {cid or ''}: {msg}")
    status |= 1 if combined_rep["errors"] else 0

    after = summarize_chunks(combined, tokenizer)
    after["excluded_content_count"] = len(exclusions)
    extraction_manifest_path = ROOT / "data" / "processed" / "corpus" / "extraction_manifest.json"
    extraction_manifest = json.loads(extraction_manifest_path.read_text(encoding="utf-8")) if extraction_manifest_path.exists() else {}
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "corpus_freeze_id": freeze_id,
        "chunker_version": "token-aware-v1",
        "tokenizer": {"model": args.model, "revision": args.revision},
        "extraction_provenance": {
            "extracted_at": extraction_manifest.get("extracted_at"),
            "parsers": extraction_manifest.get("extractor", {}),
        },
        "chunking": {"chunk_size_tokens": args.chunk_size, "overlap_tokens": args.overlap,
                     "embedding_input_limit": MAX_EMBEDDING_TOKENS},
        "before": before,
        "after": after,
        "excluded_content": exclusions,
        "excluded_page_count": len(exclusions),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  corpus summary: {after['total_chunks']} chunks; average {after['average_token_count']} tokens; max {after['maximum_token_count']}; excluded {len(exclusions)}")

    if args.test:
        print("[tests]")
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        status |= subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests" / "test_ingestion.py")], env=env).returncode
    print("done" if status == 0 else "finished with errors")
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, KeyError) as e:
        print("ERROR:", e)
        sys.exit(2)
