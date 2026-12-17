import hashlib
import io
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import faiss
import fitz  # PyMuPDF
import numpy as np

# Ensure backend directory is on sys.path and GROQ_API_KEY is set for test import
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("GROQ_API_KEY", "test-groq-key")

from fastapi.testclient import TestClient

import main
from config import Settings
from services.session_service import SessionManager


def make_pdf_bytes(text: str, encrypt_password: str | None = None) -> bytes:
    """Create a valid in-memory PDF containing the given text."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    buf = io.BytesIO()
    if encrypt_password:
        perm = fitz.PDF_PERM_ACCESSIBILITY
        doc.save(
            buf,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=encrypt_password,
            owner_pw=encrypt_password,
            permissions=perm,
        )
    else:
        doc.save(buf)
    doc.close()
    return buf.getvalue()


def deterministic_encode_texts(texts: list[str]) -> np.ndarray:
    """Deterministic local BoW-hash embeddings for offline FAISS unit tests."""
    dim = 128
    vectors = np.zeros((len(texts), dim), dtype="float32")
    for row_idx, text in enumerate(texts):
        tokens = re.findall(r"[\w\u0600-\u06FF]+", text.lower())
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % dim
            vectors[row_idx, bucket] += 1.0
        if np.linalg.norm(vectors[row_idx]) == 0:
            vectors[row_idx, 0] = 1.0
    faiss.normalize_L2(vectors)
    return vectors


class TestSessionIsolationAndAPI(unittest.TestCase):
    def setUp(self) -> None:
        # Reset session_manager per test for clean isolation
        main.session_manager = SessionManager(ttl_seconds=60, max_sessions=50)
        self.encode_patcher = patch(
            "services.vector_service._encode_texts",
            side_effect=deterministic_encode_texts,
        )
        self.encode_patcher.start()
        self.client = TestClient(main.app)

    def tearDown(self) -> None:
        self.encode_patcher.stop()

    def test_health_and_session_lifecycle(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})

        s_resp = self.client.post("/session")
        self.assertEqual(s_resp.status_code, 200)
        sid = s_resp.json()["session_id"]
        self.assertGreaterEqual(len(sid), 16)

        status_resp = self.client.get("/status", headers={"X-Session-Id": sid})
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(status_resp.json(), {"has_index": False, "document_name": None})

        del_resp = self.client.delete("/session", headers={"X-Session-Id": sid})
        self.assertEqual(del_resp.status_code, 200)

        after_del = self.client.get("/status", headers={"X-Session-Id": sid})
        self.assertEqual(after_del.status_code, 404)

    def test_missing_and_invalid_session_ids_rejected(self) -> None:
        # Missing header
        r1 = self.client.get("/status")
        self.assertEqual(r1.status_code, 400)

        # Malformed / arbitrary short or special-char ID
        r2 = self.client.get("/status", headers={"X-Session-Id": "bad-id"})
        self.assertEqual(r2.status_code, 400)

        r3 = self.client.get("/status", headers={"X-Session-Id": "../etc/passwd"})
        self.assertEqual(r3.status_code, 400)

        # Valid format but unknown session ID
        r4 = self.client.get(
            "/status", headers={"X-Session-Id": "unknown_session_id_1234567890"}
        )
        self.assertEqual(r4.status_code, 404)

    def test_two_sessions_isolated_upload_and_query(self) -> None:
        s1 = self.client.post("/session").json()["session_id"]
        s2 = self.client.post("/session").json()["session_id"]
        self.assertNotEqual(s1, s2)

        pdf1 = make_pdf_bytes(
            "Mitral stenosis causes a diastolic murmur best heard at the cardiac apex "
            "with the patient in the left lateral decubitus position. " * 3
        )
        pdf2 = make_pdf_bytes(
            "Atrial fibrillation presents with an irregularly irregular pulse and absent P waves "
            "on the twelve-lead electrocardiogram tracing. " * 3
        )

        u1 = self.client.post(
            "/upload",
            headers={"X-Session-Id": s1},
            files={"file": ("mitral_guide.pdf", pdf1, "application/pdf")},
        )
        self.assertEqual(u1.status_code, 200, u1.text)
        self.assertEqual(u1.json()["document_name"], "mitral_guide.pdf")

        u2 = self.client.post(
            "/upload",
            headers={"X-Session-Id": s2},
            files={"file": ("afib_guide.pdf", pdf2, "application/pdf")},
        )
        self.assertEqual(u2.status_code, 200, u2.text)
        self.assertEqual(u2.json()["document_name"], "afib_guide.pdf")

        with patch("main.rewrite_query", side_effect=lambda q: [q]), patch(
            "main.generate_response",
            side_effect=lambda q, ctx, hist: f"Answer based on {len(ctx)} chunks",
        ):
            a1 = self.client.post(
                "/ask",
                headers={"X-Session-Id": s1},
                json={"question": "mitral stenosis diastolic murmur cardiac apex"},
            )
            self.assertEqual(a1.status_code, 200, a1.text)
            sources1 = a1.json()["sources"]
            self.assertTrue(len(sources1) > 0)
            self.assertTrue(all(s["document"] == "mitral_guide.pdf" for s in sources1))
            self.assertTrue(
                all("Mitral stenosis" in s["text"] for s in sources1)
            )
            self.assertFalse(
                any("Atrial fibrillation" in s["text"] for s in sources1)
            )
            self.assertEqual(sources1[0]["page"], 1)
            self.assertGreaterEqual(sources1[0]["score"], 0.3)

            a2 = self.client.post(
                "/ask",
                headers={"X-Session-Id": s2},
                json={"question": "atrial fibrillation irregular pulse electrocardiogram"},
            )
            self.assertEqual(a2.status_code, 200, a2.text)
            sources2 = a2.json()["sources"]
            self.assertTrue(len(sources2) > 0)
            self.assertTrue(all(s["document"] == "afib_guide.pdf" for s in sources2))
            self.assertTrue(
                all("Atrial fibrillation" in s["text"] for s in sources2)
            )
            self.assertFalse(
                any("Mitral stenosis" in s["text"] for s in sources2)
            )

    def test_session_expiration_and_cleanup(self) -> None:
        main.session_manager = SessionManager(ttl_seconds=1, max_sessions=50)
        session = main.session_manager.create_session()
        temp_dir = session.ensure_temp_dir()
        temp_file = temp_dir / "temp.txt"
        temp_file.write_text("temp", encoding="utf-8")
        self.assertTrue(temp_dir.exists())

        time.sleep(1.15)

        # Accessing expired session rejects with 410 and cleans up resources
        r = self.client.get("/status", headers={"X-Session-Id": session.session_id})
        self.assertEqual(r.status_code, 410)
        self.assertFalse(temp_dir.exists())
        self.assertEqual(main.session_manager.active_count(), 0)

    def test_periodic_cleanup_evicts_expired_sessions(self) -> None:
        mgr = SessionManager(ttl_seconds=1, max_sessions=50)
        s = mgr.create_session()
        tdir = s.ensure_temp_dir()
        time.sleep(1.15)
        removed = mgr.cleanup_expired()
        self.assertEqual(removed, 1)
        self.assertEqual(mgr.active_count(), 0)
        self.assertFalse(tdir.exists())

    def test_concurrent_requests_do_not_corrupt_state(self) -> None:
        sessions = [self.client.post("/session").json()["session_id"] for _ in range(4)]
        pdfs = [
            make_pdf_bytes(
                f"Cardiology topic number {idx}: aortic valve stenosis murmur and echocardiography. " * 3
            )
            for idx in range(4)
        ]

        def upload_and_ask(idx: int):
            sid = sessions[idx]
            u = self.client.post(
                "/upload",
                headers={"X-Session-Id": sid},
                files={"file": (f"doc_{idx}.pdf", pdfs[idx], "application/pdf")},
            )
            if u.status_code != 200:
                return False, f"upload failed: {u.text}"

            a = self.client.post(
                "/ask",
                headers={"X-Session-Id": sid},
                json={"question": "aortic valve stenosis echocardiography"},
            )
            if a.status_code != 200:
                return False, f"ask failed: {a.text}"
            sources = a.json()["sources"]
            if not sources:
                return False, "no sources returned"
            if any(s["document"] != f"doc_{idx}.pdf" for s in sources):
                return False, f"cross-session leak in {sid}"
            if any(f"topic number {idx}" not in s["text"] for s in sources):
                return False, f"wrong content in {sid}"
            return True, "ok"

        with patch("main.rewrite_query", side_effect=lambda q: [q]), patch(
            "main.generate_response",
            return_value="جواب تجريبي بالدارجة.",
        ):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(upload_and_ask, range(4)))

        for ok, msg in results:
            self.assertTrue(ok, msg)

    def test_pdf_validation_empty_malformed_encrypted_oversized(self) -> None:
        sid = self.client.post("/session").json()["session_id"]

        # Empty PDF
        r_empty = self.client.post(
            "/upload",
            headers={"X-Session-Id": sid},
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        self.assertEqual(r_empty.status_code, 400)

        # Non-PDF extension
        r_ext = self.client.post(
            "/upload",
            headers={"X-Session-Id": sid},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(r_ext.status_code, 400)

        # Malformed PDF bytes
        r_bad = self.client.post(
            "/upload",
            headers={"X-Session-Id": sid},
            files={"file": ("bad.pdf", b"%PDF-1.4 corrupted garbage bytes", "application/pdf")},
        )
        self.assertEqual(r_bad.status_code, 400)

        # Encrypted PDF
        enc_pdf = make_pdf_bytes("Secret cardiology text", encrypt_password="secret")
        r_enc = self.client.post(
            "/upload",
            headers={"X-Session-Id": sid},
            files={"file": ("encrypted.pdf", enc_pdf, "application/pdf")},
        )
        self.assertEqual(r_enc.status_code, 400)
        self.assertIn("Encrypted", r_enc.json()["detail"])

        # Oversized PDF (patch limit to 100 bytes)
        valid_pdf = make_pdf_bytes("Aortic regurgitation diastolic murmur. " * 3)
        with patch.object(main.settings, "max_pdf_size_bytes", 100):
            r_big = self.client.post(
                "/upload",
                headers={"X-Session-Id": sid},
                files={"file": ("big.pdf", valid_pdf, "application/pdf")},
            )
            self.assertEqual(r_big.status_code, 413)

    def test_cors_restricts_origins(self) -> None:
        allowed_origin = main.settings.allowed_origins[0]
        r_ok = self.client.options(
            "/session",
            headers={
                "Origin": allowed_origin,
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(r_ok.headers.get("access-control-allow-origin"), allowed_origin)

        r_bad = self.client.options(
            "/session",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertIsNone(r_bad.headers.get("access-control-allow-origin"))

    def test_config_validation_requires_groq_key(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            cfg = Settings()
            with self.assertRaises(RuntimeError):
                cfg.validate(require_groq_key=True)


if __name__ == "__main__":
    unittest.main()
