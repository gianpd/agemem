"""Tests for the user-scoped /chat/corpus/upload endpoint.

Mirrors tests/test_api_documents.py style (TestClient + patch ingest).
The endpoint ingests into corpus/users/{user_id}/ to match the Orchestrator's
per-user corpus derivation (agents/orchestrator.py).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app import create_app


@pytest.fixture
def client():
    return TestClient(create_app())


class TestChatCorpusUpload:
    def _pdf_bytes(self) -> bytes:
        # Minimal non-empty byte payload; the suffix check happens before ingest.
        return b"%PDF-1.4\n%test\n"

    def test_rejects_unsupported_file_type(self, client):
        """Only .md, .pdf, .docx are accepted."""
        resp = client.post(
            "/api/v1/chat/corpus/upload",
            headers={"X-Agemem-User-ID": "tg_123"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 422
        assert "unsupported" in resp.json()["detail"].lower()

    def test_requires_user_id_header(self, client):
        """No user_id → 401 (path derivation cannot be safe without it)."""
        resp = client.post(
            "/api/v1/chat/corpus/upload",
            files={"file": ("doc.pdf", self._pdf_bytes(), "application/pdf")},
        )
        assert resp.status_code == 401

    def test_rejects_path_traversal_user_id(self, client):
        """user_id with path separators must be rejected."""
        resp = client.post(
            "/api/v1/chat/corpus/upload",
            headers={"X-Agemem-User-ID": "../etc"},
            files={"file": ("doc.pdf", self._pdf_bytes(), "application/pdf")},
        )
        assert resp.status_code == 400

    @patch("api.v1.chat.ingest_document_to_corpus")
    def test_successful_pdf_ingest_uses_user_corpus_path(self, mock_ingest, client):
        """Successful ingest calls ingest_document_to_corpus with corpus/users/{uid}
        and returns the parsed doc_id."""
        mock_ingest.return_value = "Successfully ingested .pdf.\n\ndoc_id: abc123"

        resp = client.post(
            "/api/v1/chat/corpus/upload",
            headers={"X-Agemem-User-ID": "tg_123"},
            files={"file": ("report.pdf", self._pdf_bytes(), "application/pdf")},
        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["doc_id"] == "abc123"
        assert body["filename"] == "report.pdf"

        # The target corpus must be the per-user path (matches orchestrator derivation)
        call_kwargs = mock_ingest.call_args.kwargs
        target: Path = call_kwargs["target_corpus"]
        assert target == Path("corpus/users/tg_123")
        assert call_kwargs["original_filename"] == "report.pdf"

    @patch("api.v1.chat.ingest_document_to_corpus")
    def test_ingest_failure_returns_500(self, mock_ingest, client):
        """If ingest_document_to_corpus reports an error, the endpoint returns 500."""
        mock_ingest.return_value = "Error ingesting .pdf: boom"

        resp = client.post(
            "/api/v1/chat/corpus/upload",
            headers={"X-Agemem-User-ID": "tg_123"},
            files={"file": ("report.pdf", self._pdf_bytes(), "application/pdf")},
        )

        assert resp.status_code == 500
        assert "boom" in resp.json()["detail"].lower()
