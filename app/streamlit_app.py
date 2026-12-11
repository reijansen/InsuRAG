"""Evidence-first Streamlit interface for the frozen InsuRAG corpus."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.runtime import get_query_service
from insurag.application import QueryResult

LOGO_PATH = Path(__file__).parent / "assets" / "insurag_logo.png"
FAVICON_PATH = Path(__file__).parent / "assets" / "insurag_favicon.png"

st.set_page_config(
    page_title="InsuRAG | PH Insurance Chatbot",
    page_icon=str(FAVICON_PATH),
    layout="centered",
    initial_sidebar_state="expanded",
)


def start_new_chat() -> None:
    """Clear temporary conversation and context for this session."""
    st.session_state.messages = []
    st.session_state.chat_context = ""
    st.session_state.suggested_prompt = None
    st.session_state.pop("pending_retry_id", None)


def retry_message(message_id: str) -> None:
    """Queue a retry for the matching answer without adding another user turn."""
    st.session_state.pending_retry_id = message_id


def _format_location(location: Any) -> str:
    if isinstance(location, str):
        return location
    return json.dumps(location, ensure_ascii=False, sort_keys=True)


def _show_result(result: QueryResult, *, message_id: str | None = None) -> None:
    if result.error_message:
        st.error(result.error_message, icon=":material/error:")
        if message_id:
            st.button(
                "Try again",
                icon=":material/refresh:",
                key=f"retry-{message_id}",
                on_click=retry_message,
                args=(message_id,),
            )
        return

    answer = result.answer
    if answer is None:
        st.error("No validated answer was returned.", icon=":material/error:")
        return

    if result.status == "conflicting_evidence":
        st.warning(
            "The supplied sources conflict. Review the cited passages before drawing a conclusion.",
            icon=":material/compare:",
        )
    elif result.status == "insufficient_evidence":
        st.info(
            "The collected materials do not establish an answer.",
            icon=":material/info:",
        )
    elif result.status == "partially_answered":
        st.warning(
            "Only the portions supported by the supplied evidence are included.",
            title="Partial answer",
            icon=":material/info:",
        )
    elif result.status == "error":
        messages = {
            "configuration_error": "Answer generation is not configured. Check the provider and model settings.",
            "provider_unavailable": "Answer generation is temporarily unavailable. Try again later.",
            "provider_error": "The configured provider could not complete this request.",
            "validation_error": "The generated response did not pass evidence or citation validation.",
        }
        st.error(
            messages.get(answer.status, "InsuRAG could not complete this request."),
            icon=":material/error:",
        )
        if answer.status == "provider_unavailable" and message_id:
            st.button(
                "Try again",
                icon=":material/refresh:",
                key=f"retry-{message_id}",
                on_click=retry_message,
                args=(message_id,),
            )
        return

    st.markdown(answer.text)
    st.caption(
        f"Evidence: {answer.evidence_sufficiency.replace('_', ' ')} · "
        f"Citation validation: {answer.citation_validation_status}"
    )
    for warning in result.warnings:
        st.caption(warning)

    evidence_by_id = {passage.chunk_id: passage for passage in result.passages}
    with st.expander("Inspect cited sources and passages"):
        if not answer.citations:
            st.write("This response has no validated passage citations.")
        for citation in answer.citations:
            passage = evidence_by_id.get(citation.passage_id)
            st.markdown(
                f"**[{citation.tag}] {citation.source_title or citation.source_id}**"
            )
            st.caption(
                f"Source: {citation.source_id} · Location: {_format_location(citation.location)}"
            )
            if citation.document_type:
                st.caption(f"Document type: {citation.document_type}")
            if citation.document_version:
                st.caption(f"Document version: {citation.document_version}")
            temporal = [
                ("Published", citation.publication_date),
                ("Effective", citation.effective_date),
                ("Amended", citation.amendment_date),
                ("Source status", citation.source_status),
            ]
            values = [f"{name}: {value}" for name, value in temporal if value]
            if values:
                st.caption(" · ".join(values))
            if passage is not None:
                st.write(passage.text)
            st.divider()

    metadata = result.metadata
    st.caption(
        f"Retrieval: {metadata.get('retrieval_strategy', 'unknown')} · "
        f"Passages: {metadata.get('included_count', 0)} of {metadata.get('retrieved_count', 0)} · "
        f"End-to-end time: {metadata.get('latency_ms', 0)} ms"
    )
    if metadata.get("failover_used"):
        st.caption("Backup model used")
    if result.excluded_passages:
        with st.expander("Passages excluded from answer context"):
            for item in result.excluded_passages:
                st.write(f"{item['passage_id']}: {item['reason']}")


st.session_state.setdefault("messages", [])
st.session_state.setdefault("chat_context", "")

with st.sidebar:
    st.image(str(LOGO_PATH), width=235, alt="InsuRAG")
    st.caption("Philippine Insurance Information")
    st.button(
        "New chat",
        icon=":material/add:",
        type="primary",
        on_click=start_new_chat,
        width="stretch",
    )
    selected_view = st.radio(
        "Navigate",
        ["Ask a question", "About this demo"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Chats and context stay in this session. They are not saved.")
    st.caption("Natural Language Processing | CMSC 197")


if selected_view == "About this demo":
    st.title("About this demo")
    st.write(
        "InsuRAG answers questions from the documents collected for this project. "
        "Each factual answer is checked against retrieved passages, and citations "
        "link back to those source records."
    )
    st.subheader("Scope and limits")
    st.write(
        "The current corpus includes selected product primers, public FAQs, "
        "Philippine laws, and selected PhilHealth materials. It is not a complete "
        "set of contracts or policy records."
    )
    st.info(
        "This prototype does not determine coverage, approval, eligibility, or "
        "product suitability. Missing or unclear information is identified "
        "rather than inferred.",
        title="Information only",
    )
    with st.expander("Corpus scope and limitations"):
        st.caption(
            "Source dates and details may be incomplete. Check current authoritative "
            "terms when the collected documents do not settle a question."
        )
    st.subheader("Temporary chat")
    st.write(
        "Messages and optional context stay in this Streamlit session. Starting "
        "a new chat clears them; ending the session discards them. The app does "
        "not save chat history or create a persistent profile."
    )
else:
    st.title("What would you like to understand?")
    st.write(
        "Ask about the materials collected for this project. Answers include "
        "source evidence where the documents support a response."
    )

    if not st.session_state.messages:
        st.caption("Choose an example or enter a question below to get started.")
        suggestions = [
            "Where does a product primer describe its benefits?",
            "What does premium mean in insurance?",
            "Help me explore documented features for my priorities.",
        ]
        suggestions_placeholder = st.empty()
        selected_suggestion = suggestions_placeholder.pills(
            "Try a question",
            suggestions,
            key="suggested_prompt",
            label_visibility="collapsed",
            width="stretch",
        )
    else:
        suggestions_placeholder = None
        selected_suggestion = None

    with st.expander("Add context", icon=":material/tune:"):
        st.write(
            "Add a non-sensitive detail about what you want to clarify or compare. "
            "It focuses retrieval for questions in this chat; it is not a "
            "saved profile or proof of eligibility."
        )
        st.text_area(
            "Context for this chat (optional)",
            key="chat_context",
            placeholder="For example: Focus on how the documents describe health benefits.",
            help="Avoid names, contact details, policy numbers, or detailed health information.",
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                _show_result(
                    message["result"], message_id=message.get("message_id")
                )
            else:
                st.write(message["content"])

    typed_question = st.chat_input(
        "Ask a question about the collected project materials"
    )
    pending_retry_id = st.session_state.pop("pending_retry_id", None)
    retry_target = next(
        (
            message
            for message in st.session_state.messages
            if message.get("role") == "assistant"
            and message.get("message_id") == pending_retry_id
        ),
        None,
    )
    submitted_question = (
        retry_target.get("question")
        if retry_target is not None
        else typed_question if typed_question is not None else selected_suggestion
    )

    if isinstance(submitted_question, str) and submitted_question.strip():
        question = submitted_question.strip()
        if suggestions_placeholder is not None:
            suggestions_placeholder.empty()
        if retry_target is None:
            st.session_state.messages.append({"role": "user", "content": question})
        context = (
            retry_target.get("context", "")
            if retry_target is not None
            else st.session_state.chat_context
        )
        try:
            with st.spinner("Finding source passages and checking the answer…"):
                result = get_query_service(
                    st.session_state.get("retrieval_strategy", "dense")
                ).query(
                    question,
                    context=context,
                )
        except Exception:  # noqa: BLE001 - show a recoverable message without implementation details.
            result = QueryResult(
                question=question,
                status="error",
                error_message=(
                    "The corpus or retrieval model could not be initialized. "
                    "Check the corpus, model cache, and application settings, then retry."
                ),
            )
        if retry_target is not None:
            retry_target["result"] = result
        else:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "message_id": uuid.uuid4().hex,
                    "question": question,
                    "context": context,
                    "result": result,
                }
            )
        st.rerun()
