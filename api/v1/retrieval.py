"""
api/v1/retrieval.py
────────────────────
Document upload and query endpoints with per-user corpus isolation.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile

from api.v1.schemas import QueryRequest, QueryResponse, QueryResult, UploadResponse
from tools.corpus import ingest_document_to_corpus, search_corpus_structured

router = APIRouter(prefix="/retrieval", tags=["retrieval"])

# Base directory for user corpora
USER_CORPUS_BASE = Path(os.getenv("USER_CORPUS_BASE", "corpus/users"))


def get_user_corpus(user_id: str) -> Path:
    """Get the corpus path for a specific user."""
    corpus = USER_CORPUS_BASE / user_id
    corpus.mkdir(parents=True, exist_ok=True)
    return corpus


def validate_user_id(user_id: str | None) -> str:
    """Validate and return user ID from header."""
    if not user_id:
        raise HTTPException(
            status_code=401,
            detail="X-Agemem-User-ID header is required"
        )
    # Basic sanitization - alphanumeric, dash, underscore only
    if not all(c.isalnum() or c in "-_" for c in user_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid X-Agemem-User-ID format. Use alphanumeric, dash, or underscore characters only."
        )
    return user_id


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
    file: UploadFile = File(...),
    doc_type: str = "document",
    labels: str = "generic",
) -> UploadResponse:
    """
    Upload a document to the user's isolated corpus.

    Accepts multipart/form-data with a file, optional doc_type, and optional labels.
    The X-Agemem-User-ID header is required and determines the corpus isolation.

    Supported file types: .md (markdown), .pdf (PDF documents), .docx (Word documents)
    """
    # Validate user ID
    validated_user_id = validate_user_id(user_id)

    # Check file extension
    filename = file.filename or "unknown"
    suffix = Path(filename).suffix.lower()

    if suffix not in (".md", ".pdf", ".docx"):
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{suffix}'. Only .md, .pdf, and .docx files are supported."
        )

    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        try:
            # Read and write uploaded content
            content = await file.read()
            tmp_file.write(content)
            tmp_file.flush()
            tmp_path = tmp_file.name
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save uploaded file: {e}"
            )

    # Get user's corpus path
    user_corpus = get_user_corpus(validated_user_id)

    # Ingest the document
    try:
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            None,
            lambda: ingest_document_to_corpus(
                path=tmp_path,
                target_corpus=user_corpus,
                doc_type=doc_type,
                labels=labels,
            ),
        )

        # Parse result before cleanup (in case of error)
        if result.startswith("Error"):
            # Clean up temporary file before raising
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass  # Already deleted
            raise HTTPException(
                status_code=500,
                detail=result
            )

        # Clean up temporary file on success
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass  # Already deleted

        # Extract doc_id from result
        import re
        doc_id_match = re.search(r'doc_id\s*[:=]\s*(\S+)', result)
        doc_id = doc_id_match.group(1) if doc_id_match else None

        return UploadResponse(
            success=True,
            doc_id=doc_id,
            filename=filename,
            message=result,
        )

    except HTTPException:
        # HTTPException already raised with cleanup done
        raise
    except Exception as e:
        # Clean up on other errors
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion failed: {e}"
        )


@router.post("/query", response_model=QueryResponse)
async def query_corpus(
    req: QueryRequest,
    user_id: Annotated[str | None, Header(alias="X-Agemem-User-ID")] = None,
) -> QueryResponse:
    """
    Query the user's isolated corpus for relevant documents.

    Accepts a query string, max_results, and search_type.
    Returns ranked snippets scoped to the user's corpus.
    Does NOT synthesize a final answer - returns raw results for caller's LLM.

    Search types:
    - keyword: Regex-based text search (fast, exact)
    - semantic: Embedding-based similarity search (semantic meaning)
    - hybrid: Combined keyword + semantic search

    The X-Agemem-User-ID header is required and determines the corpus isolation.
    """
    # Validate user ID
    validated_user_id = validate_user_id(user_id)

    # Validate search type
    valid_search_types = ("keyword", "semantic", "hybrid")
    if req.search_type not in valid_search_types:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid search_type '{req.search_type}'. Must be one of: {', '.join(valid_search_types)}"
        )

    # Get user's corpus path
    user_corpus = get_user_corpus(validated_user_id)

    # Check if corpus has any documents
    if not any(user_corpus.glob("*.md")):
        return QueryResponse(
            results=[],
            total=0,
            query=req.query,
            search_type=req.search_type,
        )

    # Perform search
    try:
        loop = asyncio.get_running_loop()
        raw_results = await loop.run_in_executor(
            None,
            lambda: search_corpus_structured(
                query=req.query,
                corpus_path=user_corpus,
                max_results=req.max_results,
                search_type=req.search_type,
            ),
        )

        # Convert to QueryResult objects
        results = [
            QueryResult(
                doc_id=r["doc_id"],
                title=r["title"],
                snippet=r["snippet"],
                score=r["score"],
                source_type=r["source_type"],
            )
            for r in raw_results
        ]

        return QueryResponse(
            results=results,
            total=len(results),
            query=req.query,
            search_type=req.search_type,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Query failed: {e}"
        )