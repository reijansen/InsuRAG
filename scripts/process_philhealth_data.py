"""Convert downloaded PhilHealth HTML and circular PDFs to searchable text."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "philhealth"
OUTPUT = ROOT / "data" / "processed" / "philhealth"
HTML_FILES = {
    "benefits.html": "benefits.txt",
    "case_rates_search.html": "case_rates_search.txt",
    "circulars_2026.html": "circulars_2026.txt",
}
SKIP_TAGS = {"script", "style", "nav", "header", "footer", "noscript"}
BLOCK_TAGS = {
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl",
    "dt", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "section", "ul",
}


class PageText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in SKIP_TAGS:
            self.skip_depth += 1
        if self.skip_depth:
            return
        if tag in BLOCK_TAGS or tag == "tr":
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        if self.skip_depth:
            return
        if tag in BLOCK_TAGS or tag == "tr":
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def get_text(self) -> str:
        lines = [" ".join(line.split()) for line in "".join(self.parts).splitlines()]
        return "\n".join(line for line in lines if line)


def process_html() -> list[dict[str, object]]:
    manifest = []
    for source_name, output_name in HTML_FILES.items():
        parser = PageText()
        parser.feed((RAW / source_name).read_text(encoding="utf-8", errors="replace"))
        text = parser.get_text()
        output_path = OUTPUT / output_name
        output_path.write_text(text + "\n", encoding="utf-8")
        manifest.append({"source_file": source_name, "text_file": output_name, "characters": len(text)})
    return manifest


def process_pdfs() -> list[dict[str, object]]:
    try:
        import pymupdf
    except ImportError as exc:
        raise SystemExit("Install PyMuPDF to extract circular PDFs: pip install pymupdf") from exc

    output_dir = OUTPUT / "circulars_2026"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for source_path in sorted((RAW / "circulars_2026").glob("*.pdf")):
        document = pymupdf.open(source_path)
        pages = []
        for number, page in enumerate(document, start=1):
            pages.append(f"[Page {number}]\n{page.get_text()}")
        text = "\n\n".join(pages).strip()
        output_path = output_dir / f"{source_path.stem}.txt"
        output_path.write_text(text + "\n", encoding="utf-8")
        manifest.append({
            "source_file": source_path.relative_to(RAW).as_posix(),
            "text_file": output_path.relative_to(ROOT / "data" / "processed").as_posix(),
            "pages": len(document),
            "characters": len(text),
            "text_extracted": bool(text),
        })
    return manifest


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "html_sources": process_html(),
        "pdf_sources": process_pdfs(),
    }
    (OUTPUT / "processing_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Processed {len(report['html_sources'])} pages and {len(report['pdf_sources'])} circular PDFs into {OUTPUT}")


if __name__ == "__main__":
    main()
