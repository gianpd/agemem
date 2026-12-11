# Agemem API — Upload & Query Endpoints Progress

**Date:** 2026-03-30
**Session:** Implement per-user document upload and query API

---

## Objective

Implement REST API endpoints for uploading documents and querying them with per-user corpus isolation, enabling client applications to build retrieval-augmented workflows without managing the underlying corpus directly.

---

## What We Did

1. **Explored existing codebase structure**
   - Reviewed existing API structure (`api/app.py`, `api/v1/documents.py`, `api/v1/schemas.py`)
   - Analyzed corpus module (`tools/corpus.py`) to understand document storage and search patterns
   - Examined ingest pipeline (`ingest/ingest.py`) for PDF and markdown processing

2. **Designed per-user isolation architecture**
   - Decided on `corpus/users/{user_id}/` directory structure
   - Added `X-Agemem-User-ID` header requirement for both endpoints

3. **Implemented new API endpoints**
   - Created `api/v1/retrieval.py` with upload and query endpoints
   - Extended `tools/corpus.py` with corpus-path-aware functions
   - Added new Pydantic schemas for request/response models

4. **Added dependency and wired router**
   - Added `python-multipart` for multipart form handling
   - Registered retrieval router in v1_router

5. **Wrote comprehensive tests**
   - 12 new tests covering authentication, validation, success, and error cases

---

## Decisions Made

### 1. Per-User Corpus Isolation via Directory Structure

**Decision:** Store each user's documents in `corpus/users/{user_id}/`

**Rationale:**
- Simple filesystem-based isolation
- Easy to backup/delete per user
- No database required for user management
- Consistent with existing corpus structure

**Alternative considered:** Single corpus with user metadata in frontmatter
- Rejected because it complicates queries and cleanup

### 2. User Identification via Header

**Decision:** Use `X-Agemem-User-ID` header for user identification

**Rationale:**
- Stateless authentication (no session management)
- Simple for API clients to implement
- Easy to extend to JWT/OAuth later

**Validation rules:**
- Required header (401 if missing)
- Alphanumeric, dash, underscore only (400 if invalid)

### 3. Query Returns Raw Results, No Synthesis

**Decision:** Query endpoint returns ranked snippets, not synthesized answers

**Rationale:**
- Mirrors Onyx's SearchTool pattern
- Gives caller's LLM full context for synthesis
- Avoids premature abstraction
- Client can implement custom RAG pipelines

**What this means for clients:**
- Client receives list of `{doc_id, title, snippet, score, source_type}`
- Client's LLM must synthesize the final answer

### 4. Search Types: keyword, semantic, hybrid

**Decision:** Support three search modes via `search_type` parameter

**Current implementation:**
- `keyword`: Token-overlap based search (working)
- `semantic`: Falls back to keyword (placeholder for embedding search)
- `hybrid`: Combined approach (currently same as keyword)

**Note:** Full semantic search requires wiring to the existing embedding infrastructure in `memory/ltm_store.py` and `memory/embedding.py`.

### 5. File Upload to Temporary Location

**Decision:** Save uploaded files to temp, then ingest

**Rationale:**
- Allows validation before processing
- Clean error handling with proper cleanup
- Consistent with existing ingest pipeline expectations

---

## Changes Made

### New Files

| File | Purpose |
|------|---------|
| `api/v1/retrieval.py` | Upload and query endpoints with per-user isolation |

### Modified Files

| File | Changes |
|------|---------|
| `api/v1/schemas.py` | Added `UploadResponse`, `QueryRequest`, `QueryResult`, `QueryResponse` |
| `api/v1/router.py` | Added `retrieval_router` |
| `tools/corpus.py` | Added `corpus_path` parameter to existing functions; added `ingest_document_to_corpus()`, `search_corpus_structured()`, `_keyword_search_structured()`, `_extract_snippet()` |
| `pyproject.toml` | Added `python-multipart>=0.0.9` dependency |
| `tests/test_api_documents.py` | Added 12 tests for upload/query endpoints |

---

## How the Program Works

### Upload Flow

```
Client Request
    │
    ▼
POST /api/v1/retrieval/upload
    ├── Headers: X-Agemem-User-ID: "user123"
    ├── Form: file (binary), doc_type, labels
    │
    ▼
Validation
    ├── Check user_id header (401 if missing)
    ├── Validate user_id format (400 if invalid)
    ├── Check file extension (.md or .pdf only, 422 if invalid)
    │
    ▼
Processing
    ├── Save upload to temp file
    ├── Determine user corpus path: corpus/users/{user_id}/
    ├── Call ingest_document_to_corpus()
    │   ├── For .md: Extract entities → Write to corpus
    │   └── For .pdf: Run docling → Extract entities → Write to corpus
    ├── Clean up temp file
    │
    ▼
Response
    └── { success, doc_id, filename, message }
```

### Query Flow

```
Client Request
    │
    ▼
POST /api/v1/retrieval/query
    ├── Headers: X-Agemem-User-ID: "user123"
    ├── Body: { query, max_results, search_type }
    │
    ▼
Validation
    ├── Check user_id header (401 if missing)
    ├── Validate user_id format (400 if invalid)
    ├── Validate search_type (422 if not keyword/semantic/hybrid)
    │
    ▼
Processing
    ├── Determine user corpus path: corpus/users/{user_id}/
    ├── Check if corpus has documents (return empty if not)
    ├── Call search_corpus_structured()
    │   ├── Tokenize query
    │   ├── Scan all .md files in corpus
    │   ├── Score by token overlap
    │   └── Extract snippets around matches
    │
    ▼
Response
    └── { results: [{doc_id, title, snippet, score, source_type}], total, query, search_type }
```

### Directory Structure After Upload

```
corpus/
├── users/
│   ├── user_abc/
│   │   ├── document1_abc123.md
│   │   └── report_def456.md
│   └── user_xyz/
│       └── contract_ghi789.md
└── (existing shared corpus files...)
```

---

## Test Results

All 19 tests pass:

```
tests/test_api_documents.py::TestHealth::test_returns_ok PASSED
tests/test_api_documents.py::TestIngestEndpoint:: (7 tests) PASSED
tests/test_api_documents.py::TestUploadEndpoint:: (5 tests) PASSED
tests/test_api_documents.py::TestQueryEndpoint:: (6 tests) PASSED
```

---

## Next Steps

### Immediate (Required for Production)

1. **Wire semantic search**
   - Connect `search_type="semantic"` to the existing embedding infrastructure
   - Use `memory/embedding.py` for query embeddings
   - Use `memory/vector_index.py` for similarity search
   - Create per-user vector indices or namespace the existing one

2. **Implement hybrid search properly**
   - Run both keyword and semantic searches
   - Merge and re-rank results by combined score
   - Deduplicate by doc_id

3. **Add rate limiting**
   - Per-user upload limits (prevent abuse)
   - Query rate limiting

### Short-Term Enhancements

4. **Document deletion endpoint**
   - `DELETE /api/v1/retrieval/documents/{doc_id}`
   - Remove from corpus and vector index

5. **List documents endpoint**
   - `GET /api/v1/retrieval/documents`
   - List all documents in user's corpus with metadata

6. **Read document endpoint**
   - `GET /api/v1/retrieval/documents/{doc_id}`
   - Return full document content

### Medium-Term

7. **Authentication integration**
   - Replace simple header with JWT validation
   - Integrate with OAuth providers

8. **Usage analytics**
   - Track uploads, queries per user
   - Storage quota management

9. **Batch operations**
   - `POST /api/v1/retrieval/upload/batch` for multiple files
   - `POST /api/v1/retrieval/query/batch` for multiple queries

---

## Open Questions

1. **Should we migrate existing corpus to shared user?**
   - Current corpus files in `corpus/` root are not user-isolated
   - Option: Create a `shared` or `public` user for existing docs

2. **How to handle large PDF uploads?**
   - Current 10-minute timeout may not be enough for very large documents
   - Consider async processing with job queue

3. **Vector index per user vs shared with namespacing?**
   - Per-user: simpler isolation, but more files
   - Shared with namespace: better for many small users, but complex queries

---

## API Reference

### Upload Document

```http
POST /api/v1/retrieval/upload
X-Agemem-User-ID: user123
Content-Type: multipart/form-data

file: (binary)
doc_type: document (optional, default: "document")
labels: generic (optional, default: "generic")
```

**Response:**
```json
{
  "success": true,
  "doc_id": "report_abc123",
  "filename": "report.pdf",
  "message": "Successfully ingested PDF.\n\ndoc_id: report_abc123"
}
```

### Query Corpus

```http
POST /api/v1/retrieval/query
X-Agemem-User-ID: user123
Content-Type: application/json

{
  "query": "contract terms and conditions",
  "max_results": 10,
  "search_type": "keyword"
}
```

**Response:**
```json
{
  "results": [
    {
      "doc_id": "contract_abc123",
      "title": "Service Agreement",
      "snippet": "...terms and conditions apply to all services...",
      "score": 0.75,
      "source_type": "keyword"
    }
  ],
  "total": 1,
  "query": "contract terms and conditions",
  "search_type": "keyword"
}
```