"""Extract text from the collected product, regulatory, and PhilHealth sources."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed" / "corpus"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def safe_source_path(relative_path: str) -> Path:
    path = (RAW / relative_path).resolve()
    if not path.is_relative_to(RAW.resolve()):
        raise ValueError(f"Source path escapes data/raw: {relative_path}")
    return path


def write_record(folder: str, source_id: str, record: dict[str, object]) -> Path:
    output_path = OUTPUT / folder / f"{source_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output_path


def extract_pdf(source_id: str, relative_path: str, metadata: dict[str, object]) -> dict[str, object]:
    path = safe_source_path(relative_path)
    with pymupdf.open(path) as document:
        pages = [
            {"page": number, "text": page.get_text("text", sort=True).strip()}
            for number, page in enumerate(document, start=1)
        ]

    return {
        "source_id": source_id,
        "source_file": Path(relative_path).as_posix(),
        "file_type": "pdf",
        "title": metadata.get("title") or metadata.get("product") or path.stem,
        "document_type": metadata.get("document_type", "philhealth_circular"),
        "product": metadata.get("product"),
        "version": metadata.get("version"),
        "index_by_default": metadata.get("index_by_default", True),
        "page_count": len(pages),
        "text_extracted": any(page["text"] for page in pages),
        "pages": pages,
    }


def extract_html(source_id: str, relative_path: str, metadata: dict[str, object]) -> dict[str, object]:
    path = safe_source_path(relative_path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for element in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        element.decompose()
    for row in soup.find_all("tr"):
        cells = row.find_all(["th", "td"])
        values = [" ".join(cell.get_text(" ", strip=True).split()) for cell in cells]
        if values:
            row.clear()
            row.append(" | ".join(values))
    text = "\n".join(
        line.strip()
        for line in soup.get_text(separator="\n").splitlines()
        if line.strip()
    )
    return {
        "source_id": source_id,
        "source_file": Path(relative_path).as_posix(),
        "file_type": "html",
        "title": metadata.get("title") or (soup.title.get_text(strip=True) if soup.title else path.stem),
        "source_url": metadata.get("url"),
        "document_type": metadata.get("type", "web_page"),
        "text_extracted": bool(text),
        "text": text,
    }


def main() -> None:
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    OUTPUT = args.output.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)

    extracted: list[dict[str, object]] = []

    product_sources = read_json(RAW / "product_sources.json")
    for source in product_sources:
        record = extract_pdf(source["source_id"], source["source_file"], source)
        output_path = write_record("pdf", source["source_id"], record)
        extracted.append({"source_id": source["source_id"], "output_file": output_path.relative_to(OUTPUT).as_posix(), "pages": record["page_count"], "text_extracted": record["text_extracted"]})

    regulatory_sources = read_json(RAW / "regulatory" / "regulatory_sources.json")
    for source in regulatory_sources:
        relative_path = f"regulatory/{source['source_file']}"
        record = extract_pdf(source["source_id"], relative_path, source)
        output_path = write_record("pdf", source["source_id"], record)
        extracted.append({"source_id": source["source_id"], "output_file": output_path.relative_to(OUTPUT).as_posix(), "pages": record["page_count"], "text_extracted": record["text_extracted"]})

    philhealth_sources = read_json(RAW / "philhealth" / "sources.json")
    for source in philhealth_sources["sources"]:
        if not source["file"].lower().endswith(".html"):
            continue
        record = extract_html(source["source_id"], f"philhealth/{source['file']}", source)
        output_path = write_record("html", source["source_id"], record)
        extracted.append({"source_id": source["source_id"], "output_file": output_path.relative_to(OUTPUT).as_posix(), "characters": len(record["text"]), "text_extracted": record["text_extracted"]})

    for circular in philhealth_sources.get("circulars", []):
        source_id = f"philhealth_circular_{circular['number'].replace('-', '_')}"
        relative_path = f"philhealth/{circular['file']}"
        record = extract_pdf(source_id, relative_path, {"title": circular["title"], "document_type": "philhealth_circular"})
        output_path = write_record("pdf", source_id, record)
        extracted.append({"source_id": source_id, "output_file": output_path.relative_to(OUTPUT).as_posix(), "pages": record["page_count"], "text_extracted": record["text_extracted"]})

    try:
        output_directory = OUTPUT.relative_to(ROOT).as_posix()
    except ValueError:
        output_directory = str(OUTPUT)

    report = {
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "extractor": {"pdf": f"PyMuPDF {pymupdf.__version__}", "html": "BeautifulSoup html.parser"},
        "output_directory": output_directory,
        "sources": extracted,
        "structured_sources": [
            "data/processed/faqs.json",
            "data/raw/philhealth/case_rates.json",
        ],
    }
    (OUTPUT / "extraction_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failed = [item["source_id"] for item in extracted if not item["text_extracted"]]
    print(f"Extracted {len(extracted)} PDF and HTML sources to {OUTPUT}")
    if failed:
        print(f"Sources without extracted text: {', '.join(failed)}")


if __name__ == "__main__":
    main()
