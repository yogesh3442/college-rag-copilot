# Smart Syllabus & Exam Revision Copilot

A modular Retrieval-Augmented Generation (RAG) study assistant built with **Python**, **Streamlit**, **Google Gemini**, and **PyMuPDF**, backed by a live **FastAPI** service hosted on Render for persistent cloud note storage.

## Architecture

- **Frontend & AI Client (`college-rag-copilot`):** Handles PDF ingestion, page-level chunking, vector embeddings, cosine similarity retrieval, and grounded Gemini generation.
- **Hosted REST Backend (`onest-api` on Render):** Decoupled FastAPI service secured via `X-API-Key` authentication (`GET /notes`, `POST /notes`) so generated answers and quizzes can be saved and accessed across sessions.

## Key Features

- **Cited PDF Doubt Solver:** Answers questions strictly from uploaded lecture notes or syllabus PDFs with inline `[Page X]` citations and similarity scores.
- **Exam & Viva Quiz Generator:** Generates 3 MCQs, 2 oral viva questions with model answers, and a 3-bullet revision summary for any topic in the PDF.
- **Rate-Limit & Retry Resilience:** Batches embedding requests to respect Free Tier quotas and automatically retries transient API spikes.
- **Cloud Note Sync:** Saves generated answers and quizzes directly to the hosted FastAPI backend.

## Tech Stack

- **UI:** Streamlit
- **LLM & Embeddings:** Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **PDF Parsing & Vector Search:** PyMuPDF (`pymupdf`), NumPy
- **Backend Integration:** Requests (`X-API-Key` authenticated REST client)

## Setup & Run Locally

1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt


   