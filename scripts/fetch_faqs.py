"""Fetch and extract the six FAQ sections from the supplied public FAQ page."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen


FAQ_URL = "https://www.inlife.com.ph/faq"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "faqs.json"

CATEGORIES = {
    "tabGeneral": "General",
    "tabInsuranceTerminologies": "Insurance Terminologies",
    "tabLifeInsuranceBasics": "Life Insurance Basics",
    "tabHealth": "Health Insurance Basics",
    "tabInsurance": "Investment Insurance Basics",
    "tabInlifeAppFaqs": "App FAQs",
}


class Element:
    def __init__(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tag = tag
        self.attrs = dict(attrs)
        self.children: list[Element | str] = []

    def text(self) -> str:
        parts = []
        for child in self.children:
            value = child.text() if isinstance(child, Element) else child
            if value.strip():
                parts.append(value)
        return " ".join(parts)


class DocumentParser(HTMLParser):
    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Element("root", [])
        self.stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = Element(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in self.VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.stack[-1].children.append(Element(tag, attrs))

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data: str) -> None:
        self.stack[-1].children.append(data)


def descendants(node: Element):
    for child in node.children:
        if isinstance(child, Element):
            yield child
            yield from descendants(child)


def clean_text(value: str) -> str:
    value = re.sub(r"\b(?:Insular\s+Life|InLife)\s+App\b", "the mobile app", value, flags=re.IGNORECASE)
    value = re.sub(r"\b(?:Insular\s+Life|InLife)\b", "the insurer", value, flags=re.IGNORECASE)
    return " ".join(value.split())


def parse_faqs(html: str) -> list[dict[str, object]]:
    parser = DocumentParser()
    parser.feed(html)
    panes = {
        node.attrs.get("id"): node
        for node in descendants(parser.root)
        if node.tag == "div" and node.attrs.get("id") in CATEGORIES
    }

    output = []
    for pane_id, title in CATEGORIES.items():
        pane = panes.get(pane_id)
        if pane is None:
            raise ValueError(f"FAQ section not found: {title}")
        nodes = list(descendants(pane))
        by_id = {node.attrs.get("id"): node for node in nodes if node.attrs.get("id")}
        entries = []
        for button in nodes:
            target = button.attrs.get("data-bs-target", "").lstrip("#")
            answer_node = by_id.get(target)
            if button.tag != "button" or not target or answer_node is None:
                continue
            question = clean_text(button.text())
            answer = clean_text(answer_node.text())
            if question and answer:
                entries.append({"question": question, "answer": answer})
        if not entries:
            raise ValueError(f"No FAQ entries extracted from: {title}")
        output.append({"category": title, "items": entries})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    request = Request(FAQ_URL, headers={"User-Agent": "InsuRAG research corpus importer"})
    with urlopen(request, timeout=30) as response:
        html = response.read().decode("utf-8", errors="replace")

    data = {
        "source_id": "provided_insurer_faq_page",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "categories": parse_faqs(html),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts = ", ".join(f"{group['category']}: {len(group['items'])}" for group in data["categories"])
    print(f"Wrote FAQ data to {args.output} ({counts})")


if __name__ == "__main__":
    main()
