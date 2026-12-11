from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from insurag.retrieval.dense import DenseRetriever


class FakeSentenceTransformer:
    constructions = 0
    corpus_encodes = 0

    def __init__(self, *args, **kwargs):
        type(self).constructions += 1
        self.max_seq_length = 512
        self.device = "cpu"

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        if isinstance(texts, list):
            type(self).corpus_encodes += 1
            values = [self._vector(text) for text in texts]
            return np.asarray(values, dtype=np.float32)
        return np.asarray(self._vector(texts), dtype=np.float32)

    @staticmethod
    def _vector(text):
        if "alpha" in text:
            return [1.0, 0.0, 0.0]
        if "beta" in text:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def chunks(*texts: str) -> list[dict]:
    return [
        {
            "chunk_id": f"chunk-{index}",
            "source_id": f"source-{index}",
            "source_title": f"Source {index}",
            "location": {"page_start": index + 1, "page_end": index + 1},
            "text": text,
            "corpus_freeze_id": "freeze-test",
        }
        for index, text in enumerate(texts)
    ]


def install_fake_model(monkeypatch):
    FakeSentenceTransformer.constructions = 0
    FakeSentenceTransformer.corpus_encodes = 0
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=FakeSentenceTransformer),
    )


def build(records, cache_dir: Path, **kwargs):
    return DenseRetriever(
        records,
        model_name="fake-model",
        revision="fake-revision",
        embedding_cache_dir=cache_dir,
        **kwargs,
    )


def test_persistent_cache_hit_preserves_dense_ranking(monkeypatch, tmp_path):
    install_fake_model(monkeypatch)
    records = chunks("alpha coverage", "beta waiting period", "other term")
    first = build(records, tmp_path)
    original_results = first.search("alpha", top_k=3)
    assert first.performance_metadata["corpus_embedding_cache"] == "miss"
    assert FakeSentenceTransformer.corpus_encodes == 1

    second = build(records, tmp_path)
    cached_results = second.search("alpha", top_k=3)
    assert second.performance_metadata["corpus_embedding_cache"] == "hit"
    assert FakeSentenceTransformer.corpus_encodes == 1
    assert cached_results == original_results


def test_cache_key_changes_when_corpus_text_changes(monkeypatch, tmp_path):
    install_fake_model(monkeypatch)
    build(chunks("alpha coverage"), tmp_path)
    changed = build(chunks("alpha coverage changed"), tmp_path)
    assert changed.performance_metadata["corpus_embedding_cache"] == "miss"
    assert FakeSentenceTransformer.corpus_encodes == 2


def test_corrupt_cache_is_rebuilt_without_failing(monkeypatch, tmp_path):
    install_fake_model(monkeypatch)
    records = chunks("alpha coverage")
    build(records, tmp_path)
    cache_file = next(tmp_path.glob("*.npz"))
    cache_file.write_bytes(b"truncated-cache")

    rebuilt = build(records, tmp_path)
    assert rebuilt.performance_metadata["corpus_embedding_cache"] == "miss"
    assert FakeSentenceTransformer.corpus_encodes == 2
    assert rebuilt.search("alpha")[0]["chunk_id"] == "chunk-0"
