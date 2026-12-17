# QalbAI · قلب AI

**مساعد RAG في أمراض القلب بالدارجة التونسية — A Tunisian Arabic (Darija) cardiology RAG assistant.**

Medical RAG chatbot: upload a cardiology PDF in an isolated temporary session, ask questions in Darija; the backend retrieves from your session's FAISS index and answers in natural Tunisian dialect, with supporting source excerpts shown below each answer.

![QalbAI UI](screenshot.png)



## Architecture

```mermaid
flowchart LR
  User([User]) --> FE[React RTL Frontend]
  FE -->|POST /session, X-Session-Id| FA[FastAPI]
  FA --> SM[In-Memory Session Manager]
  SM -->|Per-session FAISS & Chunks| VS[FAISS Search]
  FA --> RW[Query Rewriter LLM - Groq]
  RW --> VS
  VS --> AL[Answer LLM - Groq]
  AL --> RES[Answer + Sources]
  RES --> FE
  FE --> User
```

The query rewriter translates the user’s Darija question into short formal Medical Standard Arabic queries; each query searches the session's FAISS index in the same embedding space as the PDF chunks. Results are merged by best cosine similarity, and the answer LLM responds in Tunisian dialect while returning the supporting source excerpts.

## Features

- **Isolated temporary sessions** — Backend-generated unpredictable `X-Session-Id` tokens, per-session `faiss.IndexFlatIP` index and chunk store, and per-session `threading.RLock` for safe concurrent requests.
- **Automatic expiration & cleanup** — Inactive sessions expire after `SESSION_TTL_SECONDS` (default 30 minutes); both a background sweep and lazy access checks evict expired sessions and clean up indexes, chunks, and temporary files.
- **PDF validation & Arabic text pipeline** — Validates PDF size, header, corruption, and encryption; extracts text with PyMuPDF / `pdfplumber` / PyPDF2 and corrects visual-order Arabic text.
- **Retrieved source display** — Shows document name, excerpt, and reliable page number / similarity score below assistant responses.
- **Conversation memory** — Includes up to the last 4 messages in the prompt context.
- **Dark RTL Arabic UI** — Upload progress bar, Arabic error handling, session recovery on expiration, and a fixed UI medical disclaimer.

## Tech Stack

- **Embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` (shared read-only model loaded lazily on CPU)
- **LLM (rewrite + answer):** Groq Chat Completions API (`GROQ_MODEL`, default `llama-3.1-8b-instant`)
- **Backend:** Python 3.12, FastAPI, FAISS (`faiss-cpu`), PyMuPDF, `pdfplumber`, PyPDF2
- **Frontend:** React 18, Vite 5, CSS (RTL Arabic layout)

## Session Limitations

- **Single-process in-memory state** — Sessions, FAISS indexes, and chunks live in memory within a single backend process (no database, Redis, or persistent document storage).
- **Single worker required** — Run Uvicorn with `--workers 1` so all requests share the same `SessionManager`.
- **Non-persistent** — All active sessions and uploaded documents are lost on server restart.

## Repository Layout


```
rag-cardiology/
├── backend/
│   ├── .env.example            # Safe backend env template
│   ├── config.py               # Centralized env config & startup validation
│   ├── main.py                 # FastAPI app, CORS, session-scoped endpoints
│   ├── requirements.txt
│   ├── nixpacks.toml           # Single-worker start command (--workers 1)
│   ├── Procfile                # Single-worker uvicorn command (--workers 1)
│   ├── evaluate.py             # Evaluation script (20-question dataset)
│   ├── evaluation_dataset.csv
│   ├── services/
│   │   ├── session_service.py  # Thread-safe in-memory session manager & TTL cleanup
│   │   ├── pdf_service.py      # PDF validation, extraction, Arabic visual-order fix
│   │   ├── vector_service.py   # Per-session FAISS build / cosine search
│   │   └── llm_service.py      # Groq API client, prompts, query rewriting
│   └── tests/
│       └── test_sessions_and_api.py
└── frontend/
    ├── .env.example            # Safe frontend env template
    └── src/
        ├── App.jsx             # Session lifecycle, status panel, error notices
        ├── App.css
        └── components/
            ├── ChatInterface.jsx # Chat UI, retrieved sources, fixed disclaimer
            └── PDFUpload.jsx     # Session-scoped upload, progress bar, errors
```

## API

| Method | Path | Headers | Description |
|--------|------|---------|-------------|
| `GET` | `/health` | — | Health check (`{"status": "ok"}`) |
| `POST` | `/session` | — | Create a new isolated temporary session |
| `DELETE` | `/session` | `X-Session-Id` | Delete and clean up a session |
| `GET` | `/status` | `X-Session-Id` | `{ "has_index": bool, "document_name": str \| null }` |
| `POST` | `/upload` | `X-Session-Id` | Validate PDF, extract, chunk, build session FAISS index |
| `POST` | `/ask` | `X-Session-Id` | `{ question, history }` → `{ answer, sources }` |

## Environment Variables

### Backend (`backend/.env`, see `backend/.env.example`)

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `GROQ_API_KEY` | Yes | — | Groq API key (validated at startup) |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` | Groq model ID available to your API key |
| `EMBEDDING_MODEL` | No | `paraphrase-multilingual-MiniLM-L12-v2` | SentenceTransformer model name |
| `ALLOWED_ORIGINS` | No | `http://localhost:5173,http://127.0.0.1:5173,https://rag-cardiology.vercel.app` | Comma-separated explicit CORS origins (`*` is ignored) |
| `MAX_PDF_SIZE_MB` | No | `15` | Maximum uploaded PDF size in MB |
| `SESSION_TTL_SECONDS` | No | `1800` | Inactivity TTL before session expiration |
| `SESSION_CLEANUP_INTERVAL_SECONDS` | No | `60` | Background expired-session sweep interval |
| `MAX_SESSIONS` | No | `200` | Max concurrent in-memory sessions before LRU eviction |
| `SIMILARITY_THRESHOLD` | No | `0.3` | Minimum cosine similarity for retrieved chunks |
| `RETRIEVAL_TOP_K` | No | `3` | Top-k chunks retrieved per rewritten query |
| `GROQ_TIMEOUT_SECONDS` | No | `60` | Upstream Groq API request timeout |

### Frontend (`frontend/.env`, see `frontend/.env.example`)

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `VITE_API_URL` | Yes | `http://127.0.0.1:8000` | Backend API base URL |

## Local Setup & Verification

### Backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:   source .venv/bin/activate
pip install --find-links https://download.pytorch.org/whl/cpu -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` (and `GROQ_MODEL` if your Groq account uses a different model) in `backend/.env`, then start the single-worker server:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000 --workers 1
```

Run backend unit tests (uses offline deterministic embeddings and mocked LLM calls):

```bash
python -m unittest discover -s tests -v
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Lint and production build:

```bash
npm run lint
npm run build
```

## Evaluation Limitations & Known Constraints

- **Evaluation script compatibility** — `backend/evaluate.py` contains 20 domain-specific questions in `evaluation_dataset.csv` and compares answers against formal Arabic keywords, which underestimates Tunisian Darija answer quality. Additionally, `evaluate.py` was written against the earlier stateless API (`BACKEND_URL` without `X-Session-Id`) and would need session headers added to run against the current session-scoped `/ask` endpoint.
- **In-memory capacity** — Concurrent usage is bounded by `MAX_SESSIONS` and container RAM.
- **PDF support** — Encrypted/password-protected PDFs are rejected. Scanned image-only PDFs require optional Tesseract (`pytesseract` + `tesseract-ocr-ara`).

## License

MIT
