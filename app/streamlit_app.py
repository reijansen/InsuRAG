"""Phase 1 interface shell for the InsuRAG Streamlit demo."""

import streamlit as st


st.set_page_config(
    page_title="InsuRAG | Insurance information",
    layout="centered",
    initial_sidebar_state="expanded",
)


def clear_session() -> None:
    """Clear this browser session's demo state."""
    st.session_state.pop("submitted_question", None)
    st.session_state.question_input = ""


with st.sidebar:
    st.title("InsuRAG")
    st.caption("Insurance information, grounded in collected documents")
    selected_view = st.radio(
        "Navigate",
        ["Ask a question", "About this demo"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Course prototype | CMSC 197")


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
else:
    st.title("Ask about insurance")
    st.write(
        "Ask a question about the materials collected for this project. "
        "Answers and source evidence will be connected in a later phase."
    )

    with st.container(border=True):
        st.markdown("#### Example questions")
        st.markdown(
            "- What does the product primer say about its benefits?\n"
            "- What does **premium** mean in insurance?\n"
            "- Which documented product features might relate to my priorities?"
        )

    with st.expander("Add context", icon=":material/tune:"):
        st.caption(
            "Optional profile context will be added in a later phase. "
            "This demo shell does not collect profile details."
        )

    with st.form("question_form", clear_on_submit=False):
        question = st.text_area(
            "Your question",
            key="question_input",
            placeholder="Type a question about the project materials",
            height=100,
        )
        submitted = st.form_submit_button(
            "Submit question",
            type="primary",
            icon=":material/arrow_forward:",
        )

    if submitted:
        if question.strip():
            st.session_state.submitted_question = question.strip()
        else:
            st.warning("Enter a question to continue.", title="Question needed")

    if "submitted_question" in st.session_state:
        st.divider()
        st.subheader("Demo conversation")
        with st.chat_message("user"):
            st.write(st.session_state.submitted_question)
        with st.chat_message("assistant"):
            st.info(
                "This is a placeholder. Retrieval and grounded answer "
                "generation have not been connected yet.",
                title="No answer generated",
            )
        st.button(
            "Clear session",
            icon=":material/delete_sweep:",
            on_click=clear_session,
        )

    with st.expander("Corpus scope and limitations"):
        st.caption(
            "The demo is intended to answer from the project's collected "
            "documents. Those materials may be incomplete or limited in date "
            "and detail. The prototype does not determine coverage, approval, "
            "eligibility, or suitability."
        )
