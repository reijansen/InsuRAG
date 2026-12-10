"""Token-aware helpers shared by the document chunk builders."""
from __future__ import annotations

import re

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DEFAULT_CHUNK_SIZE = 400
DEFAULT_CHUNK_OVERLAP = 50
MAX_EMBEDDING_TOKENS = 512


def load_tokenizer(model_name: str = DEFAULT_EMBEDDING_MODEL, *, revision: str | None = DEFAULT_EMBEDDING_REVISION,
                   local_files_only: bool = False):
    """Load the tokenizer belonging to the configured embedding model."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("Token-aware chunking requires the transformers dependency installed with sentence-transformers.") from exc
    return AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=local_files_only)


def token_count(text: str, tokenizer) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def max_safe_chunk_size(tokenizer) -> int:
    prefix_tokens = token_count("passage: ", tokenizer)
    special_tokens = tokenizer.num_special_tokens_to_add(pair=False) if hasattr(tokenizer, "num_special_tokens_to_add") else 2
    return MAX_EMBEDDING_TOKENS - prefix_tokens - special_tokens


def normalize_lines(text: str) -> str:
    """Normalize whitespace while retaining line breaks that can encode table rows."""
    return "\n".join(" ".join(line.split()) for line in text.replace("\u200b", "").splitlines() if line.strip())


def _sentences(line: str) -> list[str]:
    # Keep legal clause labels and table rows intact; split ordinary prose at sentence ends.
    section = re.match(r"^(Section\s+\d+(?:\.\d+)*\.\s+[^.]+\.)(?:\s+)?(.*)$", line, re.I)
    if section:
        tail = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", section.group(2))
        return [section.group(1), *(part.strip() for part in tail if part.strip())]
    if re.match(r"^(?:\d+(?:\.\d+)*\.?\s|[A-Z][.)]\s|[IVX]+\.\s)", line, re.I):
        return [line]
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", line)
    return [part.strip() for part in parts if part.strip()]


def _split_oversized(unit: str, tokenizer, limit: int) -> list[str]:
    if token_count(unit, tokenizer) <= limit:
        return [unit]
    words = unit.split()
    result: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join((*current, word))
        if current and token_count(candidate, tokenizer) > limit:
            result.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
        if token_count(" ".join(current), tokenizer) > limit:
            raise ValueError("A single tokenized word exceeds the configured chunk size.")
    if current:
        result.append(" ".join(current))
    return result


def _suffix_within_tokens(text: str, tokenizer, limit: int) -> str:
    words = text.split()
    suffix: list[str] = []
    for word in reversed(words):
        candidate = [word, *suffix]
        if token_count(" ".join(candidate), tokenizer) > limit:
            break
        suffix = candidate
    return " ".join(suffix)


def chunk_text(text: str, tokenizer, *, chunk_size: int = DEFAULT_CHUNK_SIZE,
               overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Chunk text on paragraph/sentence boundaries, retaining bounded token overlap."""
    safe_limit = max_safe_chunk_size(tokenizer)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 1 <= chunk_size <= safe_limit:
        raise ValueError(f"chunk_size must be between 1 and {safe_limit} text tokens, leaving room for the embedding prefix and special tokens.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be a non-negative integer smaller than chunk_size.")

    lines = normalize_lines(text).splitlines()
    units: list[str] = []
    line_index = 0
    while line_index < len(lines):
        line = lines[line_index]
        is_table_line = "|" in line or "\t" in line
        if is_table_line:
            table_end = line_index + 1
            while table_end < len(lines) and ("|" in lines[table_end] or "\t" in lines[table_end]):
                table_end += 1
            rows = lines[line_index:table_end]
            if len(rows) > 1:
                header = rows[0]
                table_unit = [header]
                for row in rows[1:]:
                    header_tokens = token_count(header, tokenizer)
                    row_limit = chunk_size - header_tokens
                    if row_limit < 1:
                        raise ValueError("A table header consumes the configured chunk size and cannot be paired with a row.")
                    if token_count("\n".join((header, row)), tokenizer) > chunk_size:
                        if table_unit and (len(table_unit) > 1 or not units):
                            units.append("\n".join(table_unit))
                            table_unit = []
                        for row_part in _split_oversized(row, tokenizer, row_limit):
                            units.append("\n".join((header, row_part)))
                        table_unit = [header]
                        continue
                    candidate = "\n".join((*table_unit, row))
                    if table_unit and token_count(candidate, tokenizer) > chunk_size:
                        units.append("\n".join(table_unit))
                        table_unit = [header, row]
                    else:
                        table_unit.append(row)
                if table_unit and (len(table_unit) > 1 or not units):
                    units.append("\n".join(table_unit))
                line_index = table_end
                continue
        for sentence in _sentences(line):
            unit_limit = chunk_size - overlap if token_count(sentence, tokenizer) > chunk_size and overlap else chunk_size
            units.extend(_split_oversized(sentence, tokenizer, unit_limit))
        line_index += 1

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate = "\n".join((*current, unit))
        if current and token_count(candidate, tokenizer) > chunk_size:
            chunks.append("\n".join(current))
            retained: list[str] = []
            retained_tokens = 0
            for old in reversed(current):
                size = token_count(old, tokenizer)
                if retained_tokens >= overlap:
                    break
                if size > overlap - retained_tokens:
                    suffix = _suffix_within_tokens(old, tokenizer, overlap - retained_tokens)
                    if suffix:
                        retained.insert(0, suffix)
                        retained_tokens += token_count(suffix, tokenizer)
                    break
                retained.insert(0, old)
                retained_tokens += size
            current = retained
            candidate = "\n".join((*current, unit))
            while current and token_count(candidate, tokenizer) > chunk_size:
                current.pop(0)
                candidate = "\n".join((*current, unit))
        current.append(unit)
    if current:
        chunks.append("\n".join(current))
    return chunks


def bounded_chunks(text: str, tokenizer, *, chunk_size: int = DEFAULT_CHUNK_SIZE,
                   overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[str]:
    """Return non-empty text chunks; empty input yields no chunks."""
    return chunk_text(text, tokenizer, chunk_size=chunk_size, overlap=overlap) if normalize_lines(text) else []


def record_exclusion(exclusions: list[dict] | None, *, source_id: str, source_file: str | None,
                     location: dict, reason: str) -> None:
    if exclusions is not None:
        exclusions.append({"source_id": source_id, "source_file": source_file,
                           "location": location, "status": "excluded", "reason": reason})
