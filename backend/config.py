"""Centralized configuration and environment variable validation for QalbAI."""

import os
from typing import List
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self) -> None:
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
        self.groq_model: str = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
        self.embedding_model: str = os.getenv(
            "EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
        ).strip()

        raw_origins = os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,https://rag-cardiology.vercel.app",
        )
        self.allowed_origins: List[str] = [
            origin.strip().rstrip("/")
            for origin in raw_origins.split(",")
            if origin.strip() and origin.strip() != "*"
        ]

        self.max_pdf_size_mb: float = self._parse_positive_float(
            "MAX_PDF_SIZE_MB", default=15.0
        )
        self.max_pdf_size_bytes: int = int(self.max_pdf_size_mb * 1024 * 1024)

        self.session_ttl_seconds: int = self._parse_positive_int(
            "SESSION_TTL_SECONDS", default=1800
        )
        self.session_cleanup_interval_seconds: int = self._parse_positive_int(
            "SESSION_CLEANUP_INTERVAL_SECONDS", default=60
        )
        self.max_sessions: int = self._parse_positive_int(
            "MAX_SESSIONS", default=200
        )

        self.similarity_threshold: float = self._parse_float_range(
            "SIMILARITY_THRESHOLD", default=0.3, min_val=0.0, max_val=1.0
        )
        self.retrieval_top_k: int = self._parse_positive_int(
            "RETRIEVAL_TOP_K", default=3
        )
        self.groq_timeout_seconds: int = self._parse_positive_int(
            "GROQ_TIMEOUT_SECONDS", default=60
        )

    @staticmethod
    def _parse_positive_int(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be an integer.") from exc
        if val <= 0:
            raise ValueError(f"Environment variable {name} must be > 0.")
        return val

    @staticmethod
    def _parse_positive_float(name: str, default: float) -> float:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be a number.") from exc
        if val <= 0:
            raise ValueError(f"Environment variable {name} must be > 0.")
        return val

    @staticmethod
    def _parse_float_range(
        name: str, default: float, min_val: float, max_val: float
    ) -> float:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(f"Environment variable {name} must be a number.") from exc
        if not (min_val <= val <= max_val):
            raise ValueError(
                f"Environment variable {name} must be between {min_val} and {max_val}."
            )
        return val

    def validate(self, require_groq_key: bool = True) -> None:
        """Validate required configuration at startup."""
        if require_groq_key and not self.groq_api_key:
            raise RuntimeError(
                "Missing required environment variable: GROQ_API_KEY"
            )
        if not self.groq_model:
            raise RuntimeError("GROQ_MODEL must not be empty.")
        if not self.embedding_model:
            raise RuntimeError("EMBEDDING_MODEL must not be empty.")
        if not self.allowed_origins:
            raise RuntimeError(
                "ALLOWED_ORIGINS must contain at least one explicit origin."
            )


settings = Settings()
