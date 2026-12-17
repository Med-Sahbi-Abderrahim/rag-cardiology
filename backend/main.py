import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from config import settings
from services.llm_service import LLMServiceError, generate_response, rewrite_query
from services.pdf_service import (
    PDFTooLargeError,
    PDFValidationError,
    chunk_medical_text,
    extract_pdf_text,
    validate_pdf_bytes,
)
from services.session_service import (
    SessionData,
    SessionExpiredError,
    SessionInvalidError,
    SessionManager,
    SessionNotFoundError,
)
from services.vector_service import create_faiss_index, search_context

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

session_manager = SessionManager(
    ttl_seconds=settings.session_ttl_seconds,
    max_sessions=settings.max_sessions,
)


async def _periodic_session_cleanup() -> None:
    """Background loop to evict expired sessions and free their resources."""
    while True:
        await asyncio.sleep(settings.session_cleanup_interval_seconds)
        try:
            removed = session_manager.cleanup_expired()
            if removed:
                logger.info("Cleaned up %d expired session(s).", removed)
        except Exception:
            logger.exception("Error during periodic session cleanup.")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.validate(require_groq_key=True)
    cleanup_task = asyncio.create_task(_periodic_session_cleanup())
    logger.info(
        "QalbAI started (single-process in-memory sessions, TTL=%ds).",
        settings.session_ttl_seconds,
    )
    try:
        yield
    finally:
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="QalbAI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Session-Id"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server error: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error.", "code": "INTERNAL_ERROR"},
    )


class Message(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    pdf_id: Optional[str] = None
    history: Optional[List[Dict]] = None


def normalize_query_input(raw_query: str) -> str:
    """Unwrap accidentally nested JSON-string queries."""
    query = (raw_query or "").strip()
    for _ in range(3):
        try:
            parsed = json.loads(query)
        except Exception:
            break

        if isinstance(parsed, dict):
            nested = parsed.get("query")
            if isinstance(nested, str):
                query = nested.strip()
                continue
        break
    return query


def _get_validated_session(x_session_id: Optional[str]) -> SessionData:
    """Resolve and validate session ID from request header."""
    try:
        return session_manager.get_session(x_session_id)
    except SessionInvalidError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
            headers={"X-Error-Code": "SESSION_INVALID"},
        ) from exc
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
            headers={"X-Error-Code": "SESSION_NOT_FOUND"},
        ) from exc
    except SessionExpiredError as exc:
        raise HTTPException(
            status_code=410,
            detail=str(exc),
            headers={"X-Error-Code": "SESSION_EXPIRED"},
        ) from exc


async def _read_upload_with_limit(file: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded file incrementally, aborting early if size limit is exceeded."""
    chunks: List[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MB
    while True:
        data = await file.read(chunk_size)
        if not data:
            break
        total += len(data)
        if total > max_bytes:
            max_mb = max_bytes / (1024 * 1024)
            raise PDFTooLargeError(
                f"PDF exceeds maximum allowed size of {max_mb:.1f} MB."
            )
        chunks.append(data)
    return b"".join(chunks)


# -------------------------------
# 1. Health & Session endpoints
# -------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/session")
def create_session():
    session = session_manager.create_session()
    return {
        "session_id": session.session_id,
        "expires_in_seconds": settings.session_ttl_seconds,
    }


@app.delete("/session")
def delete_session(x_session_id: Optional[str] = Header(default=None)):
    session = _get_validated_session(x_session_id)
    session_manager.delete_session(session.session_id)
    return {"status": "deleted"}


@app.get("/status")
def status(x_session_id: Optional[str] = Header(default=None)):
    session = _get_validated_session(x_session_id)
    with session.lock:
        has_index = session.faiss_index is not None and session.faiss_index.ntotal > 0
        doc_name = session.document_name
    return {
        "has_index": has_index,
        "document_name": doc_name,
    }


# -------------------------------
# 2. Upload PDF (session-scoped)
# -------------------------------
@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    x_session_id: Optional[str] = Header(default=None),
):
    session = _get_validated_session(x_session_id)

    raw_filename = (file.filename or "document.pdf").strip()
    safe_filename = Path(raw_filename).name or "document.pdf"
    if not safe_filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files (.pdf) are supported.",
        )

    try:
        file_bytes = await _read_upload_with_limit(file, settings.max_pdf_size_bytes)
        validate_pdf_bytes(file_bytes, max_size_bytes=settings.max_pdf_size_bytes)

        pages = await run_in_threadpool(extract_pdf_text, file_bytes)
        chunks = await run_in_threadpool(chunk_medical_text, pages)
        faiss_index, chunks_store = await run_in_threadpool(
            create_faiss_index, chunks, safe_filename
        )

        with session.lock:
            if session.expired:
                raise HTTPException(
                    status_code=410,
                    detail="Session has expired. Please start a new session.",
                    headers={"X-Error-Code": "SESSION_EXPIRED"},
                )
            session.faiss_index = faiss_index
            session.chunks = chunks_store
            session.document_name = safe_filename
    except PDFTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except (PDFValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error processing PDF upload.")
        raise HTTPException(
            status_code=500,
            detail="Failed to process PDF document.",
        ) from exc

    return {
        "pdf_id": session.session_id,
        "document_name": safe_filename,
        "status": "success",
        "pages_count": len(pages),
        "chunks_count": len(chunks_store),
    }


# -------------------------------
# 3. Ask question (session-scoped)
# -------------------------------
@app.post("/ask")
async def ask_question(
    payload: AskRequest,
    x_session_id: Optional[str] = Header(default=None),
):
    session = _get_validated_session(x_session_id)

    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    with session.lock:
        if session.faiss_index is None or session.faiss_index.ntotal == 0:
            raise HTTPException(
                status_code=400,
                detail="No document uploaded in this session yet.",
            )
        faiss_index = session.faiss_index
        chunks_store = list(session.chunks)
        document_name = session.document_name

    query = normalize_query_input(question)
    try:
        queries = await run_in_threadpool(rewrite_query, query)
        if not queries:
            queries = [query]
    except Exception:
        queries = [query]

    context, sources = await run_in_threadpool(
        search_context,
        queries,
        faiss_index,
        chunks_store,
        None,
        None,
        document_name,
    )

    try:
        answer = await run_in_threadpool(
            generate_response, question, context, payload.history
        )
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "answer": answer,
        "sources": sources,
    }
