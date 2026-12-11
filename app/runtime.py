"""Streamlit runtime configuration and cached query-service initialization."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

SECRET_ENV_NAMES = (
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_FALLBACK_MODEL",
    "GEMINI_FALLBACK_MODELS",
    "GOOGLE_API_KEY",
    "INSURAG_PROVIDER_RETRIES",
    "INSURAG_PROVIDER_TIMEOUT",
    "INSURAG_GENERATION_TEMPERATURE",
    "INSURAG_MAX_OUTPUT_TOKENS",
)


def load_streamlit_secrets() -> None:
    """Make configured Streamlit secrets available to the existing provider router."""
    try:
        secrets = st.secrets
        for name in SECRET_ENV_NAMES:
            value = secrets.get(name)
            if value is not None and str(value).strip():
                os.environ.setdefault(name, str(value))
    except st.errors.StreamlitSecretNotFoundError:
        # A local .env or process environment is also a supported configuration source.
        return


def file_signature(path: Path) -> tuple[str, int, int, str]:
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns, digest)


@st.cache_resource(show_spinner=False)
def _cached_query_service(config, corpus_signature, freeze_signature):
    from insurag.application import build_query_service

    return build_query_service(config)


def get_query_service(strategy: str):
    """Reuse the initialized retriever until its settings or corpus files change."""
    from insurag.application import ApplicationConfig

    load_streamlit_secrets()
    started = time.perf_counter()
    config = ApplicationConfig.from_env(retrieval_strategy=strategy)
    signature_started = time.perf_counter()
    corpus_signature = file_signature(config.corpus_path)
    freeze_signature = file_signature(config.freeze_path)
    signature_ms = round((time.perf_counter() - signature_started) * 1000, 2)
    service = _cached_query_service(
        config,
        corpus_signature,
        freeze_signature,
    )
    service.runtime_metadata = {
        "corpus_signature_ms": signature_ms,
        "service_cache_lookup_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    return service
