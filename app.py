import streamlit as st
from src.api_client import APIClientError, PersonalAPIClient
from src.config import load_settings
from src.rag_engine import DocumentChunk, RAGEngine, RAGEngineError



st.set_page_config(
    page_title="Smart Syllabus & Exam Copilot",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def init_services() -> tuple[PersonalAPIClient, RAGEngine]:
    """Load validated settings once and initialize backend + RAG clients."""
    settings = load_settings()
    return PersonalAPIClient(settings), RAGEngine(settings)


def init_session_state() -> None:
    defaults = {
        "chunks": [],
        "pdf_name": "",
        "last_question": "",
        "last_answer": "",
        "last_sources": [],
        "quiz_topic": "",
        "quiz_output": "",
        "cloud_notes": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    init_session_state()

    st.title("Smart Syllabus & Exam Revision Copilot")
    st.caption("Modular RAG + Google Gemini + Hosted Render API Backend")

    try:
        api_client, rag_engine = init_services()
    except ValueError as exc:
        st.error(f"Configuration Error: {exc}")
        st.info("Check your .env file and ensure GEMINI_API_KEY and PERSONAL_API_KEY are set.")
        st.stop()

    # --- Sidebar: PDF Upload & Render Backend Check ---
    with st.sidebar:
        st.header("1. Upload Study PDF")
        uploaded_file = st.file_uploader(
            "Select lecture notes or syllabus (PDF)", type=["pdf"]
        )

        if uploaded_file is not None and st.button(
            "Process PDF", type="primary", use_container_width=True
        ):
            with st.spinner("Extracting pages and generating Gemini embeddings..."):
                try:
                    chunks: list[DocumentChunk] = rag_engine.process_pdf(
                        uploaded_file.read(), uploaded_file.name
                    )
                    st.session_state.chunks = chunks
                    st.session_state.pdf_name = uploaded_file.name
                    # Reset old outputs when a new PDF is loaded
                    st.session_state.last_answer = ""
                    st.session_state.last_sources = []
                    st.session_state.quiz_output = ""
                    st.success(
                        f"Indexed {len(chunks)} chunks from '{uploaded_file.name}'."
                    )
                except RAGEngineError as exc:
                    st.error(str(exc))

        if st.session_state.pdf_name:
            st.info(
                f"Active PDF: **{st.session_state.pdf_name}** "
                f"({len(st.session_state.chunks)} chunks)"
            )

        st.divider()
        st.header("2. Render API Status")
        if st.button("Ping Render Server", use_container_width=True):
            with st.spinner("Connecting to Render API (may take ~50s if sleeping)..."):
                try:
                    status = api_client.health_check()
                    st.success("Render API is online!")
                    st.json(status)
                except APIClientError as exc:
                    st.error(str(exc))

    # --- Main Workspace Tabs ---
    tab_ask, tab_quiz, tab_notes = st.tabs(
        ["Ask Doubt (RAG)", "Exam Quiz Generator", "Saved Cloud Notes (My API)"]
    )

    # Tab 1: Grounded RAG Q&A
    with tab_ask:
        st.subheader("Ask Questions from Your Uploaded PDF")
        question = st.text_input(
            "Enter your doubt or topic:",
            placeholder="e.g., Explain the main architecture described in unit 1",
        )

        if st.button("Get Cited Answer", type="primary"):
            if not question.strip():
                st.warning("Please type a question first.")
            elif not st.session_state.chunks:
                st.warning("Upload and process a PDF from the left sidebar first.")
            else:
                with st.spinner("Searching PDF chunks and generating answer..."):
                    try:
                        answer, sources = rag_engine.answer_question(
                            question, st.session_state.chunks
                        )
                        st.session_state.last_question = question.strip()
                        st.session_state.last_answer = answer
                        st.session_state.last_sources = sources
                    except RAGEngineError as exc:
                        st.error(str(exc))

        if st.session_state.last_answer:
            st.markdown("### Answer")
            st.write(st.session_state.last_answer)

            with st.expander("View Matched PDF Sources (RAG Citations)"):
                for src in st.session_state.last_sources:
                    st.markdown(
                        f"**{src['source']} — Page {src['page']}** "
                        f"(Similarity: `{src['score']}`)"
                    )
                    st.caption(src["text"])

            if st.button("Save Answer to My Render API"):
                with st.spinner("Saving note to Render..."):
                    try:
                        saved = api_client.save_note(
                            title=f"Q: {st.session_state.last_question}",
                            content=st.session_state.last_answer,
                        )
                        st.success(f"Saved to Render API (Note ID: {saved.get('id')})!")
                    except (APIClientError, ValueError) as exc:
                        st.error(str(exc))

    # Tab 2: Exam Quiz & Viva Generator
    with tab_quiz:
        st.subheader("Generate MCQs, Viva Questions & Revision Bullets")
        topic = st.text_input(
            "Enter chapter or concept name:",
            placeholder="e.g., Process Scheduling or Normalization",
        )

        if st.button("Generate Revision Quiz", type="primary"):
            if not topic.strip():
                st.warning("Please enter a topic name first.")
            elif not st.session_state.chunks:
                st.warning("Upload and process a PDF from the left sidebar first.")
            else:
                with st.spinner("Generating MCQs and viva questions with Gemini..."):
                    try:
                        quiz_text = rag_engine.generate_quiz(
                            topic, st.session_state.chunks
                        )
                        st.session_state.quiz_topic = topic.strip()
                        st.session_state.quiz_output = quiz_text
                    except RAGEngineError as exc:
                        st.error(str(exc))

        if st.session_state.quiz_output:
            st.markdown("### Generated Study Material")
            st.markdown(st.session_state.quiz_output)

            if st.button("Save Quiz to My Render API"):
                with st.spinner("Saving quiz to Render..."):
                    try:
                        saved = api_client.save_note(
                            title=f"Quiz: {st.session_state.quiz_topic}",
                            content=st.session_state.quiz_output,
                        )
                        st.success(f"Saved to Render API (Note ID: {saved.get('id')})!")
                    except (APIClientError, ValueError) as exc:
                        st.error(str(exc))

    # Tab 3: View Notes Stored on Live Render API
    with tab_notes:
        st.subheader("Notes Stored on Your Live Render API")
        if st.button("Fetch / Refresh Notes from Render"):
            with st.spinner("Loading notes from Render..."):
                try:
                    st.session_state.cloud_notes = api_client.get_notes()
                except APIClientError as exc:
                    st.error(str(exc))

        if st.session_state.cloud_notes:
            for note in reversed(st.session_state.cloud_notes):
                with st.container(border=True):
                    st.markdown(
                        f"**#{note.get('id', '?')} — {note.get('title', 'Untitled')}**"
                    )
                    st.write(note.get("content", ""))
        else:
            st.info("Click 'Fetch / Refresh Notes from Render' to load saved notes.")


if __name__ == "__main__":
    main()







    