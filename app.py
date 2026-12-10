import streamlit as st
from src.api_client import APIClientError, PersonalAPIClient
from src.config import Settings, load_settings
from src.rag_engine import DocumentChunk, RAGEngine, RAGEngineError

MAX_FREE_REQUESTS_PER_SESSION = 15

st.set_page_config(
    page_title="Smart Syllabus & Exam Copilot",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_base_services() -> tuple[Settings, PersonalAPIClient]:
    """Load validated settings once and initialize the Render backend client."""
    settings = load_settings()
    return settings, PersonalAPIClient(settings)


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
        "request_count": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def check_and_increment_quota(has_custom_key: bool) -> bool:
    """Protect the shared default Gemini key against session spam."""
    if has_custom_key:
        return True
    if st.session_state.request_count >= MAX_FREE_REQUESTS_PER_SESSION:
        st.error(
            f"Session limit ({MAX_FREE_REQUESTS_PER_SESSION} requests) reached on the "
            "shared demo key. Paste your own free Gemini API key in the sidebar to continue."
        )
        return False
    st.session_state.request_count += 1
    return True


def main() -> None:
    init_session_state()

    st.title("Smart Syllabus & Exam Revision Copilot")
    st.caption("Modular RAG + Google Gemini + Hosted Render API Backend")

    try:
        settings, api_client = get_base_services()
    except ValueError as exc:
        st.error(f"Configuration Error: {exc}")
        st.stop()

    # --- Sidebar: Upload, Privacy Workspace & Optional Custom Key ---
    with st.sidebar:
        st.header("1. Upload Study PDF")
        uploaded_file = st.file_uploader(
            "Select lecture notes or syllabus (PDF)", type=["pdf"]
        )

        st.header("2. Privacy & API Controls")
        workspace_code = st.text_input(
            "Private Cloud Notes Code",
            type="password",
            placeholder="e.g., yogesh-2026",
            help="Required to save or view notes privately on the cloud backend.",
        ).strip()

        custom_gemini_key = st.text_input(
            "Your Gemini API Key (Optional)",
            type="password",
            placeholder="AIzaSy...",
            help="Leave blank to use default demo quota, or paste your own free AI Studio key.",
        ).strip()

        rag_engine = RAGEngine(settings, override_api_key=custom_gemini_key)

        if not custom_gemini_key:
            remaining = MAX_FREE_REQUESTS_PER_SESSION - st.session_state.request_count
            st.caption(f"Demo quota remaining this session: **{max(remaining, 0)}** requests")

        if uploaded_file is not None and st.button(
            "Process PDF", type="primary", use_container_width=True
        ):
            if check_and_increment_quota(bool(custom_gemini_key)):
                with st.spinner("Extracting pages and generating Gemini embeddings..."):
                    try:
                        chunks: list[DocumentChunk] = rag_engine.process_pdf(
                            uploaded_file.read(), uploaded_file.name
                        )
                        st.session_state.chunks = chunks
                        st.session_state.pdf_name = uploaded_file.name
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
        st.header("3. Render API Status")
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
            max_chars=300,
            placeholder="e.g., Explain the main architecture described in unit 1",
        )

        if st.button("Get Cited Answer", type="primary"):
            if not question.strip():
                st.warning("Please type a question first.")
            elif not st.session_state.chunks:
                st.warning("Upload and process a PDF from the left sidebar first.")
            elif check_and_increment_quota(bool(custom_gemini_key)):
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
                if len(workspace_code) < 4:
                    st.warning(
                        "Enter a 'Private Cloud Notes Code' (at least 4 characters) "
                        "in the left sidebar before saving."
                    )
                else:
                    with st.spinner("Saving private note to Render..."):
                        try:
                            tagged_title = (
                                f"[{workspace_code}] Q: {st.session_state.last_question}"
                            )
                            saved = api_client.save_note(
                                title=tagged_title,
                                content=st.session_state.last_answer,
                            )
                            st.success(f"Saved privately (Note ID: {saved.get('id')})!")
                        except (APIClientError, ValueError) as exc:
                            st.error(str(exc))

    # Tab 2: Exam Quiz & Viva Generator
    with tab_quiz:
        st.subheader("Generate MCQs, Viva Questions & Revision Bullets")
        topic = st.text_input(
            "Enter chapter or concept name:",
            max_chars=150,
            placeholder="e.g., Process Scheduling or Normalization",
        )

        if st.button("Generate Revision Quiz", type="primary"):
            if not topic.strip():
                st.warning("Please enter a topic name first.")
            elif not st.session_state.chunks:
                st.warning("Upload and process a PDF from the left sidebar first.")
            elif check_and_increment_quota(bool(custom_gemini_key)):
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
                if len(workspace_code) < 4:
                    st.warning(
                        "Enter a 'Private Cloud Notes Code' (at least 4 characters) "
                        "in the left sidebar before saving."
                    )
                else:
                    with st.spinner("Saving private quiz to Render..."):
                        try:
                            tagged_title = (
                                f"[{workspace_code}] Quiz: {st.session_state.quiz_topic}"
                            )
                            saved = api_client.save_note(
                                title=tagged_title,
                                content=st.session_state.quiz_output,
                            )
                            st.success(f"Saved privately (Note ID: {saved.get('id')})!")
                        except (APIClientError, ValueError) as exc:
                            st.error(str(exc))

    # Tab 3: Filtered Private Notes from Live Render API
    with tab_notes:
        st.subheader("Your Private Cloud Notes")
        if len(workspace_code) < 4:
            st.info(
                "Enter your 'Private Cloud Notes Code' in the left sidebar to load "
                "or save notes isolated to your workspace."
            )
        else:
            if st.button("Fetch / Refresh My Notes from Render"):
                with st.spinner("Loading your workspace notes from Render..."):
                    try:
                        all_notes = api_client.get_notes()
                        prefix = f"[{workspace_code}] "
                        st.session_state.cloud_notes = [
                            {
                                **note,
                                "clean_title": str(note.get("title", ""))[len(prefix) :],
                            }
                            for note in all_notes
                            if str(note.get("title", "")).startswith(prefix)
                        ]
                    except APIClientError as exc:
                        st.error(str(exc))

            if st.session_state.cloud_notes:
                for note in reversed(st.session_state.cloud_notes):
                    with st.container(border=True):
                        st.markdown(
                            f"**#{note.get('id', '?')} — {note.get('clean_title', 'Untitled')}**"
                        )
                        st.write(note.get("content", ""))
            else:
                st.info("No notes found for this workspace code yet.")


if __name__ == "__main__":
    main()



    