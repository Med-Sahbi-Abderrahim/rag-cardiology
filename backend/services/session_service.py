"""In-memory session manager for isolated temporary RAG sessions.

Note: Sessions are stored in-memory within a single backend process.
Deployment must run with a single worker process; sessions are lost on restart.
"""

import re
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


class SessionError(Exception):
    """Base error for session lookup/validation failures."""


class SessionInvalidError(SessionError):
    """Raised when a session ID is missing or malformed."""


class SessionNotFoundError(SessionError):
    """Raised when a session ID does not exist."""


class SessionExpiredError(SessionError):
    """Raised when a session existed or timed out and is no longer valid."""


@dataclass
class SessionData:
    """Isolated per-session state."""

    session_id: str
    created_at: float
    last_accessed_at: float
    lock: threading.RLock = field(default_factory=threading.RLock)
    faiss_index: Optional[Any] = None
    chunks: List[Dict[str, Any]] = field(default_factory=list)
    document_name: Optional[str] = None
    temp_dir: Optional[Path] = None
    expired: bool = False

    def ensure_temp_dir(self) -> Path:
        """Create an isolated temporary directory for this session if needed."""
        if self.temp_dir is None or not self.temp_dir.exists():
            self.temp_dir = Path(
                tempfile.mkdtemp(prefix=f"qalbai_{self.session_id[:8]}_")
            )
        return self.temp_dir

    def cleanup_resources(self) -> None:
        """Release index, chunks, and any temporary files."""
        with self.lock:
            self.expired = True
            self.faiss_index = None
            self.chunks = []
            self.document_name = None
            if self.temp_dir is not None:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
                self.temp_dir = None


class SessionManager:
    """Thread-safe in-memory manager for temporary user sessions."""

    def __init__(self, ttl_seconds: int = 1800, max_sessions: int = 200) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self._lock = threading.RLock()
        self._sessions: Dict[str, SessionData] = {}

    @staticmethod
    def is_valid_session_id(session_id: Optional[str]) -> bool:
        if not session_id or not isinstance(session_id, str):
            return False
        return bool(_SESSION_ID_RE.fullmatch(session_id))

    def create_session(self) -> SessionData:
        """Generate a new unpredictable session ID and register its state."""
        now = time.monotonic()
        with self._lock:
            self._cleanup_expired_locked(now)
            if len(self._sessions) >= self.max_sessions:
                # Evict least-recently-accessed session to bound memory.
                oldest_id = min(
                    self._sessions,
                    key=lambda sid: self._sessions[sid].last_accessed_at,
                )
                oldest = self._sessions.pop(oldest_id)
                oldest.cleanup_resources()

            session_id = secrets.token_urlsafe(32)
            while session_id in self._sessions:
                session_id = secrets.token_urlsafe(32)

            session = SessionData(
                session_id=session_id,
                created_at=now,
                last_accessed_at=now,
            )
            self._sessions[session_id] = session
            return session

    def get_session(self, session_id: Optional[str]) -> SessionData:
        """Retrieve an active session, rejecting missing/invalid/expired IDs."""
        if not session_id or not isinstance(session_id, str) or not session_id.strip():
            raise SessionInvalidError("Session ID is required.")
        if not self.is_valid_session_id(session_id):
            raise SessionInvalidError("Invalid session ID format.")

        now = time.monotonic()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError("Session not found or expired.")

            if now - session.last_accessed_at > self.ttl_seconds or session.expired:
                self._sessions.pop(session_id, None)
                session.cleanup_resources()
                raise SessionExpiredError("Session has expired. Please start a new session.")

            session.last_accessed_at = now
            return session

    def delete_session(self, session_id: str) -> bool:
        """Explicitly delete and clean up a session."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.cleanup_resources()
        return True

    def cleanup_expired(self) -> int:
        """Remove all expired sessions and clean up their resources."""
        now = time.monotonic()
        with self._lock:
            return self._cleanup_expired_locked(now)

    def _cleanup_expired_locked(self, now: float) -> int:
        expired_ids = [
            sid
            for sid, session in self._sessions.items()
            if (now - session.last_accessed_at > self.ttl_seconds) or session.expired
        ]
        for sid in expired_ids:
            session = self._sessions.pop(sid)
            session.cleanup_resources()
        return len(expired_ids)

    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)
