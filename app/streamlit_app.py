"""Phase 1 conversational shell for the InsuRAG Streamlit demo."""

from pathlib import Path

import streamlit as st


LOGO_PATH = Path(__file__).parent / "assets" / "insurag_logo.png"
FAVICON_PATH = Path(__file__).parent / "assets" / "insurag_favicon.png"
PLACEHOLDER_RESPONSE = (
    "Retrieval and grounded answer generation are not connected yet. "
    "No verified insurance answer or source citation has been produced."
)

st.set_page_config(
    page_title="InsuRAG | PH Insurance Chatbot",
    page_icon=str(FAVICON_PATH),
    layout="centered",
    initial_sidebar_state="expanded",
)


def start_new_chat() -> None:
    """Clear conversation and optional context for this session."""
    st.session_state.messages = []
    st.session_state.chat_context = ""
    st.session_state.suggested_prompt = None


st.session_state.setdefault("messages", [])
st.session_state.setdefault("chat_context", "")

with st.sidebar:
    st.image(
        str(LOGO_PATH),
        width=235,
    )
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
        "InsuRAG is a course prototype for exploring information in the "
        "documents collected for this project. Answers will rely on those "
        "materials and should show their supporting evidence."
    )

    st.subheader("Scope and limits")
    st.write(
        "The current corpus includes selected product primers, public FAQs, "
        "Philippine laws, and selected PhilHealth materials. It is not a "
        "complete set of contracts or policy records."
    )
    st.info(
        "This prototype does not determine coverage, approval, eligibility, "
        "or product suitability. Missing or unclear information should be "
        "identified rather than inferred.",
        title="Information only",
    )
    with st.expander("Corpus scope and limitations"):
        st.caption(
            "The demo is intended to answer from the project's collected "
            "documents. Those materials may be incomplete or limited in date "
            "and detail. The prototype does not determine coverage, approval, "
            "eligibility, or suitability."
        )
    st.subheader("Temporary chat")
    st.write(
        "Each browser session has its own conversation. The app keeps messages "
        "and optional context in session memory only. Starting a new chat clears "
        "them, and ending the session discards them. The app does not create a "
        "saved profile or persistent chat history."
    )
else:
    st.title("What would you like to understand?")
    st.write(
        "Ask about the materials collected for this project. Answers and source "
        "evidence will be connected in a later phase."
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
            "Add a non-sensitive detail to focus this chat, such as what you "
            "want to compare or clarify. This is temporary context, not a "
            "saved profile."
        )
        st.text_area(
            "Context for this chat (optional)",
            key="chat_context",
            placeholder="For example: Focus on how the documents describe health benefits.",
            help="Avoid names, contact details, policy numbers, or detailed health information.",
        )
        st.caption(
            "Context stays in this session. No answer model is connected, so "
            "context is not used to generate responses yet."
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                st.info(
                    message["content"],
                    title="Demo placeholder — not a generated answer",
                )
            else:
                st.write(message["content"])

    typed_question = st.chat_input(
        "Ask a question about the collected project materials"
    )
    submitted_question = (
        typed_question
        if typed_question is not None
        else selected_suggestion
    )

    if isinstance(submitted_question, str) and submitted_question.strip():
        question = submitted_question.strip()
        if suggestions_placeholder is not None:
            suggestions_placeholder.empty()
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": PLACEHOLDER_RESPONSE,
            }
        )
        st.rerun()
