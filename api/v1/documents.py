"""
api/v1/documents.py
────────────────────
Document ingestion endpoints — including multipart upload for Onyx bridge.
"""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Header, HTTPException, UploadFile

from api.v1.schemas import (
    DocumentInfo,
    DocumentListResponse,
    DocumentResponse,
    IngestRequest,
    IngestResponse,
    UploadResponse,
)
from tools.corpus import ingest_document, ingest_document_to_corpus, list_documents

router = APIRouter(prefix="/documents", tags=["documents"])

# Base directory for user corpora
USER_CORPUS_BASE = Path(os.getenv("USER_CORPUS_BASE", "corpus/users"))


def _get_user_corpus(user_id: str) -> Path:
    """Get the corpus path for a specific user."""
    corpus = USER_CORPUS_BASE / user_id
    corpus.mkdir(parents=True, exist_ok=True)
    return corpus


def _validate_user_id(user_id: str | None) -> str:
    """Validate and return user ID from header."""
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="X-Agemem-User-ID header is required",
        )
    if not all(c.isalnum() or c in "-_" for c in user_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Agemem-User-ID format. Use alphanumeric, dash, or underscore characters only.",
        )
    return user_id


@router.get("/list")
def list_user_documents(
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
) -> DocumentListResponse:
    """List all documents in the user's corpus."""
    validated_user_id = _validate_user_id(user_id)
    user_corpus = _get_user_corpus(validated_user_id)

    import json as _json
    raw = _json.loads(list_documents(corpus_path=user_corpus))
    docs = [
        DocumentInfo(
            doc_id=d["doc_id"],
            title=d["title"],
            type=d["type"],
            date=d.get("date") or "",
        )
        for d in raw.get("documents", [])
    ]
    return DocumentListResponse(documents=docs, count=len(docs))


@router.get("/{doc_id}", response_model=DocumentResponse)
def get_document(
    doc_id: str,
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
) -> DocumentResponse:
    """
    Retrieve the full markdown text of an ingested document by its doc_id.

    Reads the `.md` file from the user's corpus directory, strips the YAML
    frontmatter, and returns the markdown body along with document metadata.

    This is the canonical way for external services (e.g., the tenant) to
    retrieve extracted text after PDF ingestion — eliminating filesystem coupling.
    """
    validated_user_id = _validate_user_id(user_id)
    user_corpus = _get_user_corpus(validated_user_id)

    target_file = user_corpus / f"{doc_id}.md"
    if not target_file.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Document '{doc_id}' not found in corpus for user '{validated_user_id}'.",
        )

    try:
        raw = target_file.read_text(encoding="utf-8")
    except IOError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to read document '{doc_id}': {e}",
        )

    # Parse YAML frontmatter
    title = doc_id.replace("_", " ").title()
    doc_type = "unknown"
    doc_date = ""
    markdown_text = raw

    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            import yaml as _yaml
            try:
                meta = _yaml.safe_load(parts[1]) or {}
            except _yaml.YAMLError:
                meta = {}

            title = meta.get("doc_title", title)
            doc_type = meta.get("doc_type", doc_type)
            raw_date = meta.get("doc_date", "")
            # Handle both string and date objects
            from datetime import date as _date
            if isinstance(raw_date, _date):
                doc_date = raw_date.isoformat()
            else:
                doc_date = str(raw_date) if raw_date else ""

            # Body text = everything after second "---"
            markdown_text = parts[2].strip()

    return DocumentResponse(
        doc_id=doc_id,
        title=title,
        doc_type=doc_type,
        doc_date=doc_date,
        markdown_text=markdown_text,
    )


@router.post("/ingest")
async def ingest(req: IngestRequest) -> IngestResponse:
    """
    Ingest a document into the Agemem corpus (by file path).

    Supports `.md`, `.pdf`, and `.docx` files. Returns the assigned `doc_id` on success.
    """
    file_path = Path(req.path)

    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.path}")

    suffix = file_path.suffix.lower()
    if suffix not in (".md", ".pdf", ".docx"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Only .md, .pdf, and .docx are supported.",
        )

    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None,
        lambda: ingest_document(
            path=req.path,
            doc_type=req.doc_type,
            labels=req.labels,
        ),
    )

    if result.startswith("Error"):
        raise HTTPException(status_code=500, detail=result)

    doc_id: str | None = None
    if "doc_id:" in result:
        doc_id = result.split("doc_id:")[-1].strip().split()[0].rstrip(".,")

    return IngestResponse(success=True, doc_id=doc_id, message=result)


@router.post("/upload")
async def upload_document(
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
    file: UploadFile = File(...),
    doc_type: str = "document",
    labels: str = "generic",
) -> dict:
    """
    Accept a multipart file upload, save to per-user corpus, and run the ingest pipeline.

    This is the endpoint called by the bridge. It accepts multipart/form-data
    and uses the X-Agemem-User-ID header to isolate corpora per user.

    Supported file types: .md (markdown), .pdf (PDF documents), .docx (Word documents)
    """
    validated_user_id = _validate_user_id(user_id)

    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()

    if suffix not in (".md", ".pdf", ".docx"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Only .md, .pdf, and .docx files are supported.",
        )

    # Save uploaded file to a temporary location for ingest
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        try:
            content = await file.read()
            tmp_file.write(content)
            tmp_file.flush()
            tmp_path = tmp_file.name
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save uploaded file: {e}",
            )

    user_corpus = _get_user_corpus(validated_user_id)

    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: ingest_document_to_corpus(
                path=tmp_path,
                target_corpus=user_corpus,
                doc_type=doc_type,
                labels=labels,
                original_filename=filename,
            ),
        )

        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass

        if result.startswith("Error"):
            raise HTTPException(status_code=500, detail=result)

        # Extract doc_id from the result message
        doc_id_match = re.search(r"doc_id\s*[:=]\s*(\S+)", result)
        doc_id = doc_id_match.group(1) if doc_id_match else None

        return {
            "success": True,
            "doc_id": doc_id,
            "filename": filename,
            "status": "ok",
            "user_id": validated_user_id,
            "message": result,
        }

    except HTTPException:
        raise
    except Exception as e:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {e}",
        )
