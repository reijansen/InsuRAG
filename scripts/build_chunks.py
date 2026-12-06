"""Build the chunk files and validate them, in one command.

    python scripts/build_chunks.py            # build FAQ chunks + validate
    python scripts/build_chunks.py --test     # ...and run tests/test_ingestion.py too

Works from any folder and needs no PYTHONPATH. Currently builds FAQ chunks only; primer, law and
PhilHealth chunkers get added to STEPS below as they are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insurag.ingestion.faq import build_faq_chunks, load_freeze_id, write_jsonl as write_faq_jsonl  # noqa: E402
from insurag.ingestion.primer import build_primer_chunks, write_jsonl as write_primer_jsonl  # noqa: E402
from insurag.ingestion.validate import validate_file  # noqa: E402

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


def step_faq(root: Path, freeze_id: str, out_dir: Path, freeze_path: Path, skip_hash: bool) -> Path:
    faqs = root / "data" / "processed" / "faqs.json"
    if not faqs.is_file():
        raise FileNotFoundError(f"{faqs} not found (the file is named faqs.json, with an s)")
    if not skip_hash:
        print("  " + check_frozen_input(freeze_path, faqs, root))
    chunks = build_faq_chunks(faqs, freeze_id)
    out = out_dir / "faq_chunks.jsonl"
    write_faq_jsonl(chunks, out)
    print(f"  wrote {len(chunks)} FAQ chunks to {out.relative_to(root).as_posix()}")
    return out


def step_primers(root: Path, freeze_id: str, out_dir: Path, freeze_path: Path, skip_hash: bool) -> list[Path]:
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
        chunks = build_primer_chunks(primer, freeze_id)
        out = out_dir / f"{source_id}_chunks.jsonl"
        write_primer_jsonl(chunks, out)
        print(f"  wrote {len(chunks)} {source_id} chunks to {out.relative_to(root).as_posix()}")
        outputs.append(out)
    return outputs


# Add new steps here as other source types are implemented.
STEPS = [("FAQ", step_faq), ("PRIMERS", step_primers)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--freeze", type=Path, help="path to corpus_freeze.json (default: search the repo)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed" / "chunks")
    ap.add_argument("--skip-hash-check", action="store_true", help="do not compare inputs with the frozen checksums")
    ap.add_argument("--test", action="store_true", help="also run tests/test_ingestion.py with pytest")
    args = ap.parse_args(argv)

    freeze_path = (args.freeze or find_freeze_file(ROOT)).resolve()
    freeze_id = load_freeze_id(freeze_path)
    print(f"freeze file: {freeze_path}\nfreeze id:   {freeze_id}")

    status = 0
    build_outputs = []
    for name, step in STEPS:
        print(f"[{name}]")
        result = step(ROOT, freeze_id, args.out_dir, freeze_path, args.skip_hash_check)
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

    combined = args.out_dir / "corpus_chunks.jsonl"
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
