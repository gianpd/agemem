#!/usr/bin/env python3
"""
Agemem Document Embedding & RAG Script
======================================

Takes a file as input, chunks it, generates embeddings using the Agemem
embedding stack (Qwen3-Embedding-0.6B → 1024-dim), and stores them in a
sqlite-vec database for semantic retrieval.

Usage:
    python scripts/embed_document.py document.pdf
    python scripts/embed_document.py notes.md --chunk-size 2048 --chunk-overlap 200
    python scripts/embed_document.py report.docx --search "quarterly revenue"
    python scripts/embed_document.py article.txt --db my_embeddings.db --table docs

────────────────────────────────────────────────────────────────────────────
Supported file extensions
────────────────────────────────────────────────────────────────────────────

  .pdf   — Parsed via Docling (same pipeline as ingest.py). Handles native
           and scanned PDFs with automatic OCR detection. Tables, sections,
           and formatting are preserved in the extracted markdown.
  .docx  — Parsed via Docling. Word documents are converted to markdown.
  .md    — Read directly as UTF-8 text. No conversion needed.
  .txt   — Read directly as UTF-8 text. Plain text, no preprocessing.

  Other text-based formats (.rst, .org, .csv) can be read as plain text
  but are not explicitly handled — they'd need a --force-text flag or
  custom parsing logic.

────────────────────────────────────────────────────────────────────────────
Chunking strategy
────────────────────────────────────────────────────────────────────────────

The document is split into overlapping chunks using a hierarchical
boundary-respecting strategy:

  1. Split on markdown section boundaries (##, ### headings)
     → Preserves document structure and topical coherence.

  2. Within each section, split on paragraph boundaries (double newlines)
     → Respects natural text units.

  3. Long paragraphs are split on sentence boundaries
     → Uses punctuation-aware splitting (., !, ?, newlines).

  4. Chunk boundaries are adjusted with configurable overlap
     → Default: chunk_size=4000 chars (~1000 tokens), overlap=200 chars.

  5. Each chunk tracks its source document, section path, and position
     → Enables source attribution during retrieval.

Why not larger chunks? The embedding model (Qwen3-Embedding-0.6B) accepts
up to 80,000 chars per text, but retrieval precision drops with very large
chunks — the embedding represents a "blurred average" of too much content.
Smaller chunks (~500-2000 tokens) give sharper retrieval at the cost of
more storage. The default of ~1000 tokens is a balanced starting point.

────────────────────────────────────────────────────────────────────────────
Embedding model & size limits
────────────────────────────────────────────────────────────────────────────

Model:     Qwen/Qwen3-Embedding-0.6B (loaded via sentence-transformers)
Dimension: 1024 (float32 → 4096 bytes per embedding)
Max input: 80,000 characters / ~30,000 estimated tokens per text
           Texts exceeding this are automatically truncated (head 75% +
           tail 25%) by the EmbeddingModule before encoding.
Batch:     32 texts max per GPU batch (auto-chunked internally)

Storage cost per chunk:
  - vec0 index:   1024 × 4 bytes = 4,096 bytes
  - ltm_entries:  variable (content + metadata)
  - ~5 KB total per chunk (content-dependent)

Examples:
  - 1,000 chunks → ~5 MB
  - 100,000 chunks → ~500 MB (still well within sqlite-vec's practical limit)

────────────────────────────────────────────────────────────────────────────
Retrieval pipeline
────────────────────────────────────────────────────────────────────────────

Once embeddings are stored, retrieval uses the same two-stage pipeline
as the Agemem LTM system (memory/retrieval.py):

  Stage 1 — Semantic broad-pass:
    - Embed the query text
    - Query the vec0 virtual table for top_k × 3 candidates
    - Uses cosine distance: vec_distance_cosine(embedding, query_vec)

  Stage 2 — Recency-decay re-rank:
    - Convert distance to similarity: sim = 1.0 - distance
    - Calculate recency_factor = exp(-age_days × 0.01)
    - Final score: sim × 0.5 + recency × 0.3 + learning_score × 0.2
    - Return top_k results sorted by final_score descending

For document RAG, recency is less important than for conversational
memory, so the default weights can be tuned. This script stores all
chunks with learning_score=0.5 and created_at=now, which means retrieval
initially relies purely on semantic similarity.

────────────────────────────────────────────────────────────────────────────
Database schema
────────────────────────────────────────────────────────────────────────────

Uses the same sqlite-vec schema as Agemem's LTM store:

  CREATE TABLE {table}_entries (
      entry_id     TEXT PRIMARY KEY,
      content      TEXT NOT NULL,
      created_at   REAL NOT NULL,
      updated_at   REAL NOT NULL,
      access_count INTEGER DEFAULT 0,
      learning_score REAL DEFAULT 0.0,
      tags         TEXT,          -- JSON array: [doc_id, section_path, chunk_idx]
      source_turn  INTEGER DEFAULT 0,
      embedding    BLOB,          -- float32 raw bytes
      embedding_model TEXT DEFAULT 'Qwen3-Embedding-0.6B',
      embedding_dim   INTEGER DEFAULT 1024
  );

  CREATE VIRTUAL TABLE {table}_vec_index
  USING vec0(entry_id TEXT PRIMARY KEY, embedding FLOAT[1024]);

Default table prefix: "doc_" (doc_entries, doc_vec_index).

────────────────────────────────────────────────────────────────────────────
Dependencies (all from the Agemem stack)
────────────────────────────────────────────────────────────────────────────

  - memory/embedding.py    → EmbeddingModule (Qwen3-Embedding-0.6B)
  - memory/vector_index.py → sqlite-vec insert, query operations
  - memory/migrations.py   → Schema setup (adapted for document table)
  - ingest/ingest.py       → PDF/DOCX → markdown conversion (Docling)

  External packages: sentence-transformers, sqlite-vec, numpy, docling (for PDF/DOCX)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# Ensure the project root is on sys.path so we can import Agemem modules
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

EMBEDDING_DIM = 1024
EMBEDDING_MODEL_NAME = "Qwen3-Embedding-0.6B"
DEFAULT_CHUNK_SIZE = 4000   # characters (~1000 tokens)
DEFAULT_CHUNK_OVERLAP = 200  # characters
DEFAULT_TABLE_PREFIX = "doc"
DEFAULT_DB_PATH = "document_embeddings.db"
DEFAULT_TOP_K = 5

# ─────────────────────────────────────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────────────────────────────────────


def split_by_sections(text: str) -> list[tuple[str, str]]:
    """
    Split markdown text into sections, preserving header hierarchy.

    Returns a list of (section_path, section_text) tuples.
    section_path is the header breadcrumb, e.g. "## Introduction > ### Background".
    """
    lines = text.split("\n")
    sections: list[tuple[str, str]] = []
    current_path: list[str] = []
    current_lines: list[str] = []

    header_pattern = re.compile(r"^(#{1,4})\s+(.+)$")

    for line in lines:
        m = header_pattern.match(line)
        if m:
            # Save current section if it has content
            if current_lines:
                path_str = " > ".join(current_path) if current_path else "(top)"
                sections.append((path_str, "\n".join(current_lines)))

            level = len(m.group(1))
            title = m.group(2).strip()

            # Adjust path hierarchy: pop deeper levels
            while len(current_path) >= level:
                current_path.pop()
            current_path.append(f"{'#' * level} {title}")
            current_lines = [line]
        else:
            current_lines.append(line)

    # Don't forget the last section
    if current_lines:
        path_str = " > ".join(current_path) if current_path else "(top)"
        sections.append((path_str, "\n".join(current_lines)))

    return sections


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split text into overlapping chunks for embedding.

    Strategy (hierarchical, boundary-respecting):
      1. Split on markdown section headings — each section becomes one or
         more chunks, preserving topical coherence.
      2. Within each section, split on paragraph boundaries.
      3. Long paragraphs are split on sentence boundaries.
      4. Chunks overlap by `chunk_overlap` characters to avoid cutting
         entities or facts at boundaries.

    Args:
        text: Document text (markdown or plain).
        chunk_size: Target max characters per chunk (default 4000 ≈ 1000 tokens).
        chunk_overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        List of dicts with keys: content, section_path, chunk_index, char_start, char_end.
    """
    sections = split_by_sections(text)
    chunks: list[dict] = []

    for section_path, section_text in sections:
        # Split section into paragraphs
        paragraphs = section_text.split("\n\n")
        section_chunks: list[str] = []
        current_chunk: list[str] = []
        current_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If this paragraph alone exceeds chunk_size, split on sentences
            if len(para) > chunk_size:
                # Flush current chunk first
                if current_chunk:
                    section_chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_len = 0

                sentences = re.split(r"(?<=[.!?])\s+", para)
                sent_chunk: list[str] = []
                sent_len = 0
                for sentence in sentences:
                    if sent_len + len(sentence) > chunk_size and sent_chunk:
                        section_chunks.append(" ".join(sent_chunk))
                        # Overlap: keep last sentence as context bridge
                        if len(sent_chunk) > 1:
                            sent_chunk = sent_chunk[-1:]
                            sent_len = len(sent_chunk[0])
                        else:
                            sent_chunk = []
                            sent_len = 0
                    sent_chunk.append(sentence)
                    sent_len += len(sentence)
                if sent_chunk:
                    section_chunks.append(" ".join(sent_chunk))
                continue

            # Normal paragraph flow
            if current_len + len(para) > chunk_size and current_chunk:
                section_chunks.append("\n\n".join(current_chunk))
                # Overlap: keep last paragraph
                if chunk_overlap > 0 and len(current_chunk) > 1:
                    overlap_text = current_chunk[-1]
                    current_chunk = [overlap_text] if len(overlap_text) < chunk_overlap * 3 else []
                    current_len = sum(len(c) for c in current_chunk)
                else:
                    current_chunk = []
                    current_len = 0

            current_chunk.append(para)
            current_len += len(para)

        # Flush remaining
        if current_chunk:
            section_chunks.append("\n\n".join(current_chunk))

        # Build chunk metadata
        for i, chunk_content in enumerate(section_chunks):
            # Find position in original text for attribution
            char_start = text.find(chunk_content[:100]) if i == 0 else -1
            char_end = char_start + len(chunk_content) if char_start >= 0 else -1

            chunks.append({
                "content": chunk_content,
                "section_path": section_path,
                "chunk_index": i,
                "section_chunk_total": len(section_chunks),
                "char_start": char_start,
                "char_end": char_end,
            })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Document parsing
# ─────────────────────────────────────────────────────────────────────────────


def parse_file(file_path: Path) -> tuple[str, str]:
    """
    Parse a file to markdown text. Returns (markdown_text, doc_title).

    Supported: .pdf (Docling), .docx (Docling), .md (direct), .txt (direct).
    """
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return _parse_pdf(file_path)
    elif suffix == ".docx":
        return _parse_docx(file_path)
    elif suffix in (".md", ".txt", ".rst", ".org", ".csv", ".json"):
        text = file_path.read_text(encoding="utf-8")
        title = file_path.stem.replace("_", " ").title()
        return text, title
    else:
        # Try reading as plain text
        try:
            text = file_path.read_text(encoding="utf-8")
            title = file_path.stem.replace("_", " ").title()
            logger.warning("Unknown extension '.%s', reading as plain text", suffix)
            return text, title
        except UnicodeDecodeError:
            raise ValueError(
                f"Cannot parse '{file_path.suffix}' files. "
                f"Supported extensions: .pdf, .docx, .md, .txt"
            )


def _parse_pdf(pdf_path: Path) -> tuple[str, str]:
    """Parse a PDF using Docling (same pipeline as ingest.py)."""
    from ingest.ingest import parse_pdf

    print(f"  Parsing PDF with Docling (this may take a while for large files)...")
    markdown, sections = parse_pdf(pdf_path, fast_mode=True)
    title = _extract_title(markdown, pdf_path.stem)
    return markdown, title


def _parse_docx(docx_path: Path) -> tuple[str, str]:
    """Parse a DOCX using Docling."""
    from ingest.ingest import parse_docx as parse_docx_ingest

    print(f"  Parsing DOCX with Docling...")
    markdown, sections = parse_docx_ingest(docx_path)
    title = _extract_title(markdown, docx_path.stem)
    return markdown, title


def _extract_title(markdown: str, fallback: str) -> str:
    """Extract the first H1 heading, or use the fallback."""
    m = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    return m.group(1).strip() if m else fallback.replace("_", " ").title()


# ─────────────────────────────────────────────────────────────────────────────
# Database setup (adapted from memory/migrations.py pattern)
# ─────────────────────────────────────────────────────────────────────────────


def _load_vec_extension(conn: sqlite3.Connection) -> bool:
    """Load the sqlite-vec extension. Returns True on success."""
    try:
        conn.enable_load_extension(True)
        import sqlite_vec
        sqlite_vec.load(conn)
        return True
    except Exception as e:
        logger.error("Failed to load sqlite-vec: %s", e)
        return False


def setup_document_db(db_path: str, table_prefix: str = DEFAULT_TABLE_PREFIX) -> sqlite3.Connection:
    """
    Initialize the document embedding database.

    Creates the entries table and vec0 virtual table with the given prefix.
    Returns an open SQLite connection.
    """
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_file))
    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"

    vec_loaded = _load_vec_extension(conn)

    # Create entries table
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {entries_table} (
            entry_id        TEXT PRIMARY KEY,
            content         TEXT NOT NULL,
            created_at      REAL NOT NULL,
            updated_at      REAL NOT NULL,
            access_count    INTEGER DEFAULT 0,
            learning_score  REAL DEFAULT 0.0,
            tags            TEXT,
            source_turn     INTEGER DEFAULT 0,
            embedding       BLOB,
            embedding_model TEXT DEFAULT '{EMBEDDING_MODEL_NAME}',
            embedding_dim   INTEGER DEFAULT {EMBEDDING_DIM}
        )
    """)

    # Create vec0 virtual index
    if vec_loaded:
        conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {vec_table}
            USING vec0(
                entry_id  TEXT PRIMARY KEY,
                embedding FLOAT[{EMBEDDING_DIM}]
            )
        """)
        print(f"  Vector index '{vec_table}' ready (dim={EMBEDDING_DIM})")
    else:
        print(f"  [warn] sqlite-vec not available — semantic search disabled")

    conn.commit()
    return conn


# ─────────────────────────────────────────────────────────────────────────────
# Embedding & storage
# ─────────────────────────────────────────────────────────────────────────────


def get_embedder():
    """Get the Agemem EmbeddingModule singleton (lazy-loads the model)."""
    from memory.embedding import EmbeddingModule
    return EmbeddingModule.get_instance()


def embed_chunks(
    chunks: list[dict],
    embedder,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Generate embeddings for all chunks using the Agemem stack.

    Uses batch encoding (up to 32 texts at a time, matching the model's
    MAX_BATCH_SIZE). Long texts are auto-truncated by EmbeddingModule.

    Returns an array of shape (len(chunks), 1024).
    """
    texts = [c["content"] for c in chunks]
    print(f"  Generating embeddings for {len(texts)} chunks...")

    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        print(f"    Batch {i // batch_size + 1}/{(len(texts) - 1) // batch_size + 1} "
              f"({len(batch)} chunks)...")
        batch_embeddings = embedder.embed_batch(batch)
        all_embeddings.append(batch_embeddings)

    result = np.vstack(all_embeddings)
    print(f"  Embeddings generated: shape={result.shape}, "
          f"memory={result.nbytes / 1024:.1f} KB")
    return result


def store_chunks(
    conn: sqlite3.Connection,
    chunks: list[dict],
    embeddings: np.ndarray,
    doc_id: str,
    doc_title: str,
    table_prefix: str = DEFAULT_TABLE_PREFIX,
) -> int:
    """
    Store chunks and their embeddings in the database.

    Each chunk gets:
      - An entry in {prefix}_entries (content + metadata)
      - An embedding in {prefix}_vec_index (for cosine similarity search)
      - Tags: JSON array [doc_id, section_path, chunk_idx]

    Returns the number of chunks stored.
    """
    import sqlite_vec

    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"
    now = time.time()
    stored = 0

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        # Build entry_id: doc_id + chunk index (deterministic for idempotency)
        content_hash = hashlib.sha1(chunk["content"].encode()).hexdigest()[:12]
        entry_id = f"{doc_id}_{i:05d}_{content_hash}"

        tags = json.dumps([
            doc_id,
            doc_title,
            chunk["section_path"],
            f"chunk_{chunk['chunk_index']}",
        ])

        # Normalize embedding to unit norm (cosine similarity via dot product)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        # Store in entries table
        embedding_blob = embedding.astype(np.float32).tobytes()
        conn.execute(
            f"""INSERT OR REPLACE INTO {entries_table}
                (entry_id, content, created_at, updated_at, learning_score, tags, source_turn, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry_id,
                chunk["content"],
                now,
                now,
                0.5,  # neutral learning score — retrieval relies on semantic similarity
                tags,
                chunk["chunk_index"],
                embedding_blob,
            ),
        )

        # Store in vec0 index
        serialized = sqlite_vec.serialize_float32(embedding)
        conn.execute(
            f"INSERT OR REPLACE INTO {vec_table} (entry_id, embedding) VALUES (?, ?)",
            (entry_id, serialized),
        )

        stored += 1

    conn.commit()
    return stored


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval
# ─────────────────────────────────────────────────────────────────────────────


def search_chunks(
    conn: sqlite3.Connection,
    query: str,
    embedder,
    top_k: int = DEFAULT_TOP_K,
    table_prefix: str = DEFAULT_TABLE_PREFIX,
) -> list[dict]:
    """
    Retrieve the most semantically similar chunks for a query.

    Uses the same two-stage pipeline as Agemem's memory/retrieval.py:
      1. Broad-pass: query vec0 for top_k × 3 candidates by cosine distance
      2. Re-rank: combine semantic similarity + chunk metadata scoring

    Returns list of dicts with: entry_id, content, score, section_path, chunk_index.
    """
    import sqlite_vec

    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"

    # Stage 1: Semantic broad-pass
    query_embedding = embedder.embed_text(query)
    norm = np.linalg.norm(query_embedding)
    if norm > 0:
        query_embedding = query_embedding / norm

    serialized = sqlite_vec.serialize_float32(query_embedding)
    candidate_count = top_k * 3

    cursor = conn.execute(
        f"""
        SELECT entry_id, vec_distance_cosine(embedding, ?) as distance
        FROM {vec_table}
        ORDER BY distance
        LIMIT ?
        """,
        (serialized, candidate_count),
    )
    candidates = [(row[0], row[1]) for row in cursor.fetchall()]

    if not candidates:
        return []

    # Fetch metadata for candidates
    entry_ids = [eid for eid, _ in candidates]
    distances = {eid: dist for eid, dist in candidates}

    placeholders = ",".join("?" * len(entry_ids))
    cursor = conn.execute(
        f"""
        SELECT entry_id, content, learning_score, created_at, tags
        FROM {entries_table}
        WHERE entry_id IN ({placeholders})
        """,
        entry_ids,
    )
    metadata = {
        row[0]: {
            "content": row[1],
            "learning_score": row[2] or 0.0,
            "created_at": row[3],
            "tags": row[4],
        }
        for row in cursor.fetchall()
    }

    # Stage 2: Re-rank
    now = time.time()
    scored = []

    for entry_id in entry_ids:
        if entry_id not in metadata:
            continue

        meta = metadata[entry_id]
        distance = distances.get(entry_id, 1.0)
        similarity = 1.0 - distance

        # Parse tags for structure scoring
        tags = json.loads(meta["tags"]) if meta["tags"] else []
        section_path = tags[2] if len(tags) > 2 else ""

        # Bonus for early chunks in a section (intro/conclusion tend to be
        # more informative than mid-section detail)
        position_bonus = 0.0
        chunk_tag = tags[3] if len(tags) > 3 else ""
        chunk_idx = int(chunk_tag.replace("chunk_", "")) if "chunk_" in chunk_tag else 0
        if chunk_idx == 0:
            position_bonus = 0.05  # small boost for lead chunks

        # Recency factor (less important for documents, but included for
        # compatibility with the Agemem retrieval contract)
        age_days = (now - meta["created_at"]) / 86_400
        recency_factor = np.exp(-age_days * 0.01)

        # Final score: semantic 60%, learning 10%, recency 20%, position 10%
        final_score = (
            similarity * 0.60
            + meta["learning_score"] * 0.10
            + recency_factor * 0.20
            + position_bonus
        )

        scored.append({
            "entry_id": entry_id,
            "content": meta["content"],
            "score": round(final_score, 4),
            "similarity": round(similarity, 4),
            "section_path": section_path,
            "chunk_index": chunk_idx,
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Embed a document into the Agemem vector database for semantic RAG.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s report.pdf
  %(prog)s contract.docx --chunk-size 2048 --chunk-overlap 100
  %(prog)s notes.md --search "meeting conclusions about Q3 targets"
  %(prog)s book.txt --db my_books.db --table my_book
  %(prog)s paper.pdf --top-k 10 --search "experimental methodology"
        """,
    )
    parser.add_argument("file", help="Path to document file (.pdf, .docx, .md, .txt)")
    parser.add_argument(
        "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
        help=f"Max characters per chunk (default: {DEFAULT_CHUNK_SIZE}, ~1000 tokens)",
    )
    parser.add_argument(
        "--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
        help=f"Character overlap between chunks (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--db", default=DEFAULT_DB_PATH,
        help=f"SQLite database path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--table", default=DEFAULT_TABLE_PREFIX,
        help=f"Table name prefix (default: '{DEFAULT_TABLE_PREFIX}' → {DEFAULT_TABLE_PREFIX}_entries, {DEFAULT_TABLE_PREFIX}_vec_index)",
    )
    parser.add_argument(
        "--search", metavar="QUERY", default=None,
        help="Search existing embeddings instead of ingesting (skips chunking + embedding)",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"Number of results for search (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Show database statistics and exit",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging",
    )

    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    # ── Stats-only mode ──────────────────────────────────────────────────
    if args.stats:
        _show_stats(args.db, args.table)
        return

    # ── Search-only mode ─────────────────────────────────────────────────
    if args.search:
        _do_search(args.db, args.table, args.search, args.top_k)
        return

    # ── Ingest mode ──────────────────────────────────────────────────────
    file_path = Path(args.file)
    if not file_path.exists():
        print(f"[error] File not found: {args.file}")
        sys.exit(1)

    print("=" * 60)
    print("Agemem Document Embedding")
    print("=" * 60)
    print(f"  File:        {file_path.name}")
    print(f"  Extension:   {file_path.suffix}")
    print(f"  Chunk size:  {args.chunk_size:,} chars (~{args.chunk_size // 4} tokens)")
    print(f"  Overlap:     {args.chunk_overlap} chars")
    print(f"  Database:    {args.db}")
    print(f"  Table:       {args.table}_entries / {args.table}_vec_index")
    print(f"  Embedding:   {EMBEDDING_MODEL_NAME} ({EMBEDDING_DIM}-dim)")
    print()

    # Step 1: Parse
    print(f"[1/4] Parsing document...")
    t0 = time.time()
    text, title = parse_file(file_path)
    print(f"  Title:       {title}")
    print(f"  Text length: {len(text):,} chars (~{len(text) // 4:,} tokens)")
    print(f"  Parse time:  {time.time() - t0:.1f}s")

    # Step 2: Chunk
    print(f"\n[2/4] Chunking document...")
    t0 = time.time()
    chunks = chunk_text(text, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    doc_id = re.sub(r"\W+", "_", file_path.stem.lower()).strip("_")
    doc_hash = hashlib.md5(text.encode()).hexdigest()[:6]
    doc_id = f"{doc_id}_{doc_hash}"

    print(f"  Chunks:      {len(chunks)}")
    if chunks:
        avg_len = sum(len(c["content"]) for c in chunks) / len(chunks)
        print(f"  Avg chunk:   {avg_len:,.0f} chars (~{avg_len / 4:,.0f} tokens)")
        sections = set(c["section_path"] for c in chunks)
        print(f"  Sections:    {len(sections)}")
    print(f"  Chunk time:  {time.time() - t0:.1f}s")

    # Step 3: Embed
    print(f"\n[3/4] Loading embedding model and generating embeddings...")
    t0 = time.time()
    embedder = get_embedder()
    print(f"  Model:       {embedder.MODEL_NAME}")
    print(f"  Dim:         {embedder.EMBEDDING_DIM}")
    embeddings = embed_chunks(chunks, embedder)
    print(f"  Embed time:  {time.time() - t0:.1f}s")

    # Step 4: Store
    print(f"\n[4/4] Storing in database...")
    t0 = time.time()
    conn = setup_document_db(args.db, args.table)
    count = store_chunks(conn, chunks, embeddings, doc_id, title, args.table)
    conn.close()
    print(f"  Stored:      {count} chunks")
    print(f"  Store time:  {time.time() - t0:.1f}s")

    # Summary
    print(f"\n" + "=" * 60)
    print(f"Ingestion complete!")
    print(f"  Document:  {title}")
    print(f"  Chunks:    {count}")
    print(f"  Database:  {Path(args.db).resolve()}")
    print(f"\nSearch it:")
    print(f"  python scripts/embed_document.py {args.file} --search \"your query\" --db {args.db} --table {args.table}")
    print("=" * 60)


def _do_search(db_path: str, table_prefix: str, query: str, top_k: int) -> None:
    """Run a search query against existing embeddings."""
    db_file = Path(db_path)
    if not db_file.exists():
        print(f"[error] Database not found: {db_path}")
        print(f"Run ingestion first, or specify --db if using a custom path.")
        sys.exit(1)

    conn = setup_document_db(db_path, table_prefix)
    embedder = get_embedder()

    print("=" * 60)
    print(f"Search: \"{query}\"")
    print(f"Database: {db_file.resolve()}")
    print("=" * 60)

    results = search_chunks(conn, query, embedder, top_k=top_k, table_prefix=table_prefix)
    conn.close()

    if not results:
        print("\nNo results found.")
        return

    print(f"\nTop {len(results)} results:\n")
    for i, r in enumerate(results, 1):
        # Truncate content for display
        content_preview = r["content"][:300].replace("\n", " ")
        if len(r["content"]) > 300:
            content_preview += "..."

        print(f"── {i}. [{r['section_path']}]  (score: {r['score']:.4f}, sim: {r['similarity']:.4f})")
        print(f"   {content_preview}")
        print()


def _show_stats(db_path: str, table_prefix: str) -> None:
    """Show database statistics."""
    db_file = Path(db_path)
    if not db_file.exists():
        print(f"No database found at {db_path}")
        return

    conn = sqlite3.connect(str(db_file))
    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"

    # Check if tables exist
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (entries_table,)
    )
    if not cursor.fetchone():
        print(f"Table '{entries_table}' not found in {db_path}")
        conn.close()
        return

    # Count entries
    cursor = conn.execute(f"SELECT COUNT(*) FROM {entries_table}")
    entry_count = cursor.fetchone()[0]

    cursor = conn.execute(
        f"SELECT COUNT(DISTINCT json_extract(tags, '$[0]')) FROM {entries_table}"
    )
    doc_count = cursor.fetchone()[0]

    # Average chunk size
    cursor = conn.execute(f"SELECT AVG(LENGTH(content)) FROM {entries_table}")
    avg_len = cursor.fetchone()[0] or 0

    # Database file size
    file_size = db_file.stat().st_size if db_file.exists() else 0

    print("=" * 60)
    print(f"Database: {db_file.resolve()}")
    print(f"Table prefix: {table_prefix}")
    print("=" * 60)
    print(f"  Total chunks:       {entry_count:,}")
    print(f"  Unique documents:   {doc_count}")
    print(f"  Avg chunk length:   {avg_len:,.0f} chars")
    print(f"  Database file size: {file_size / 1024:.1f} KB")
    print(f"  Embedding dim:      {EMBEDDING_DIM}")

    if doc_count > 0:
        cursor = conn.execute(
            f"SELECT DISTINCT json_extract(tags, '$[0]') as doc_id, "
            f"json_extract(tags, '$[1]') as title, "
            f"COUNT(*) as chunks "
            f"FROM {entries_table} GROUP BY doc_id"
        )
        print(f"\n  Documents:")
        for row in cursor.fetchall():
            print(f"    - {row[1]} ({row[0]}): {row[2]} chunks")

    conn.close()


if __name__ == "__main__":
    main()
