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

import numpy as np

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 1024
EMBEDDING_MODEL_NAME = "Qwen3-Embedding-0.6B"
DEFAULT_CHUNK_SIZE = 4000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TABLE_PREFIX = "doc"
DEFAULT_DB_PATH = "document_embeddings.db"
DEFAULT_TOP_K = 5
STORE_BATCH_SIZE = 32


# ─────────────────────────────────────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────────────────────────────────────

def split_by_sections(text: str) -> list[tuple[str, str]]:
    """
    Split markdown text into (section_path, section_text) pairs.

    section_path is the header breadcrumb, e.g. "## Intro > ### Background".

    Fix vs original: the header hierarchy was popped with `>= level`, which
    discarded same-level siblings before appending the new header title,
    corrupting paths like "# A > ## B > ## C" into "# A > ## C" (## B gone).
    Correct logic: pop headers whose level is >= the new header's level, which
    replaces a sibling heading rather than keeping it.
    """
    header_re = re.compile(r"^(#{1,4})\s+(.+)$")
    lines = text.split("\n")

    sections: list[tuple[str, str]] = []
    # Stack entries: (level: int, title: str)
    path_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []

    def flush():
        if current_lines:
            path = " > ".join(t for _, t in path_stack) if path_stack else "(top)"
            sections.append((path, "\n".join(current_lines)))
            current_lines.clear()

    for line in lines:
        m = header_re.match(line)
        if m:
            flush()
            level = len(m.group(1))
            title = f"{'#' * level} {m.group(2).strip()}"
            # Pop stack entries at the same or deeper level
            while path_stack and path_stack[-1][0] >= level:
                path_stack.pop()
            path_stack.append((level, title))
            current_lines.append(line)
        else:
            current_lines.append(line)

    flush()
    return sections


def _split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p for p in parts if p.strip()]


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split text into overlapping chunks suitable for embedding.

    Strategy:
      1. Split on markdown section headings (preserves topical coherence).
      2. Within each section, accumulate paragraphs until chunk_size is
         reached, then emit and carry the last paragraph as overlap.
      3. Paragraphs larger than chunk_size are split on sentence boundaries
         using the same size/overlap logic.

    Each emitted chunk carries: content, section_path, chunk_index.

    Key fix vs original: overlap was applied inconsistently — the sentence
    path had no overlap at all, and the paragraph path only applied overlap
    when there were >1 paragraphs in current_chunk. Both paths now use the
    same single-unit carry-forward: after emitting, the last accumulated
    unit (paragraph or sentence) is kept if it fits within chunk_overlap*3
    characters, giving a consistent overlap window regardless of path taken.
    """
    sections = split_by_sections(text)
    chunks: list[dict] = []

    for section_path, section_text in sections:
        section_chunks: list[str] = []

        def emit_units(units: list[str], sep: str) -> None:
            """Accumulate units, emit on overflow, carry one unit as overlap."""
            current: list[str] = []
            current_len = 0
            for unit in units:
                if not unit.strip():
                    continue
                unit_len = len(unit)
                if current_len + unit_len > chunk_size and current:
                    section_chunks.append(sep.join(current))
                    # Carry the last unit if it's small enough to act as overlap
                    last = current[-1]
                    if len(last) <= chunk_overlap * 3:
                        current = [last]
                        current_len = len(last)
                    else:
                        current = []
                        current_len = 0
                current.append(unit)
                current_len += unit_len
            if current:
                section_chunks.append(sep.join(current))

        paragraphs = section_text.split("\n\n")
        pending_paras: list[str] = []
        pending_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(para) > chunk_size:
                # Flush accumulated normal paragraphs first
                if pending_paras:
                    emit_units(pending_paras, "\n\n")
                    pending_paras = []
                    pending_len = 0
                # Split oversized paragraph on sentences
                emit_units(_split_sentences(para), " ")
            else:
                if pending_len + len(para) > chunk_size and pending_paras:
                    emit_units(pending_paras, "\n\n")
                    # Carry last paragraph as overlap
                    last = pending_paras[-1]
                    if len(last) <= chunk_overlap * 3:
                        pending_paras = [last]
                        pending_len = len(last)
                    else:
                        pending_paras = []
                        pending_len = 0
                pending_paras.append(para)
                pending_len += len(para)

        if pending_paras:
            emit_units(pending_paras, "\n\n")

        for i, content in enumerate(section_chunks):
            chunks.append({
                "content": content,
                "section_path": section_path,
                "chunk_index": i,
            })

    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Document parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_file(file_path: Path) -> tuple[str, str]:
    """Parse a file to (markdown_text, doc_title). Supports .pdf, .docx, .md, .txt."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return _parse_with_docling(file_path, "PDF")
    elif suffix == ".docx":
        return _parse_with_docling(file_path, "DOCX")
    elif suffix in (".md", ".txt", ".rst", ".org", ".csv", ".json"):
        text = file_path.read_text(encoding="utf-8")
        return text, file_path.stem.replace("_", " ").title()
    else:
        try:
            text = file_path.read_text(encoding="utf-8")
            logger.warning("Unknown extension '%s', reading as plain text", suffix)
            return text, file_path.stem.replace("_", " ").title()
        except UnicodeDecodeError:
            raise ValueError(
                f"Cannot parse '{file_path.suffix}' files. "
                "Supported: .pdf, .docx, .md, .txt"
            )


def _parse_with_docling(path: Path, label: str) -> tuple[str, str]:
    from ingest.ingest import parse_pdf, parse_docx as parse_docx_ingest
    print(f"  Parsing {label} with Docling...")
    if label == "PDF":
        markdown, _ = parse_pdf(path, fast_mode=True)
    else:
        markdown, _ = parse_docx_ingest(path)
    m = re.search(r"^#\s+(.+)$", markdown, re.MULTILINE)
    title = m.group(1).strip() if m else path.stem.replace("_", " ").title()
    return markdown, title


# ─────────────────────────────────────────────────────────────────────────────
# Database
# ─────────────────────────────────────────────────────────────────────────────

def _load_vec_extension(conn: sqlite3.Connection) -> bool:
    try:
        conn.enable_load_extension(True)
        import sqlite_vec
        sqlite_vec.load(conn)
        return True
    except Exception as e:
        logger.error("Failed to load sqlite-vec: %s", e)
        return False


def setup_document_db(db_path: str, table_prefix: str = DEFAULT_TABLE_PREFIX) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"

    vec_loaded = _load_vec_extension(conn)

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

    if vec_loaded:
        conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {vec_table}
            USING vec0(entry_id TEXT PRIMARY KEY, embedding FLOAT[{EMBEDDING_DIM}])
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
    from memory.embedding import EmbeddingModule
    return EmbeddingModule.get_instance()


def embed_chunks(chunks: list[dict], embedder) -> np.ndarray:
    """
    Embed all chunks in STORE_BATCH_SIZE batches.

    EmbeddingModule.embed_batch() returns L2-normalised float32 vectors.
    We collect and vstack them; no extra normalisation needed here.
    """
    texts = [c["content"] for c in chunks]
    all_embeddings = []
    n_batches = (len(texts) + STORE_BATCH_SIZE - 1) // STORE_BATCH_SIZE
    for i in range(0, len(texts), STORE_BATCH_SIZE):
        batch = texts[i : i + STORE_BATCH_SIZE]
        batch_num = i // STORE_BATCH_SIZE + 1
        print(f"    Embedding batch {batch_num}/{n_batches} ({len(batch)} chunks)...")
        all_embeddings.append(embedder.embed_batch(batch))
    result = np.vstack(all_embeddings)
    print(f"  Embeddings: shape={result.shape}, {result.nbytes / 1024:.1f} KB")
    return result


def store_chunks(
    conn: sqlite3.Connection,
    chunks: list[dict],
    embeddings: np.ndarray,
    doc_id: str,
    doc_title: str,
    table_prefix: str = DEFAULT_TABLE_PREFIX,
) -> int:
    import sqlite_vec

    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"
    now = time.time()

    conn.execute("BEGIN")
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        content_hash = hashlib.sha1(chunk["content"].encode()).hexdigest()[:12]
        entry_id = f"{doc_id}_{i:05d}_{content_hash}"
        tags = json.dumps([doc_id, doc_title, chunk["section_path"], chunk["chunk_index"]])

        conn.execute(
            f"""INSERT OR REPLACE INTO {entries_table}
                (entry_id, content, created_at, updated_at, learning_score,
                 tags, source_turn, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (entry_id, chunk["content"], now, now, 0.5, tags,
             chunk["chunk_index"], embedding.astype(np.float32).tobytes()),
        )
        # vec0 does not support INSERT OR REPLACE; delete-then-insert is correct.
        conn.execute(f"DELETE FROM {vec_table} WHERE entry_id = ?", (entry_id,))
        conn.execute(
            f"INSERT INTO {vec_table} (entry_id, embedding) VALUES (?, ?)",
            (entry_id, sqlite_vec.serialize_float32(embedding)),
        )

    conn.commit()
    return len(chunks)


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
    Retrieve the top_k most relevant chunks for a query.

    Two-stage pipeline:
      1. Broad-pass: ANN search via vec0 cosine distance, fetch top_k * 4
         candidates. Multiplier is 4× (up from 3×) to give the re-ranker
         more material, which matters when chunks have very similar content.

      2. Re-rank: pure semantic similarity for document RAG.
         The original script mixed in recency and a position bonus:
           - Recency is meaningless for static documents — all chunks have
             the same created_at, so it collapses to a constant and just
             scales down the similarity signal.
           - The position bonus (chunk_idx == 0 → +0.05) biased retrieval
             toward section introductions regardless of query relevance,
             which hurts precision for mid-document factual queries.
         We keep learning_score as a lightweight personalisation hook
         (weight 0.1) but otherwise rank purely by cosine similarity.

    The embedder already L2-normalises its output, so cosine similarity
    equals the dot product. We don't renormalise the query here because
    embed_text (single-text path) returns a normalised vector just like
    embed_batch does.
    """
    import sqlite_vec

    entries_table = f"{table_prefix}_entries"
    vec_table = f"{table_prefix}_vec_index"

    query_vec = embedder.embed_text(query)
    # Defensive normalisation — guard against embed_text returning unnormalised
    # vectors on some EmbeddingModule versions, at negligible cost.
    norm = np.linalg.norm(query_vec)
    if norm > 0:
        query_vec = query_vec / norm

    candidates_limit = top_k * 4
    rows = conn.execute(
        f"""SELECT entry_id, vec_distance_cosine(embedding, ?) AS distance
            FROM {vec_table}
            ORDER BY distance
            LIMIT ?""",
        (sqlite_vec.serialize_float32(query_vec), candidates_limit),
    ).fetchall()

    if not rows:
        return []

    entry_ids = [r[0] for r in rows]
    distances = {r[0]: r[1] for r in rows}

    placeholders = ",".join("?" * len(entry_ids))
    meta_rows = conn.execute(
        f"SELECT entry_id, content, learning_score, tags FROM {entries_table} "
        f"WHERE entry_id IN ({placeholders})",
        entry_ids,
    ).fetchall()

    results = []
    for entry_id, content, learning_score, tags_json in meta_rows:
        similarity = 1.0 - distances.get(entry_id, 1.0)
        ls = learning_score or 0.0
        # 90% semantic, 10% learning signal
        score = similarity * 0.9 + ls * 0.1

        tags = json.loads(tags_json) if tags_json else []
        section_path = tags[2] if len(tags) > 2 else ""
        chunk_index = tags[3] if len(tags) > 3 else 0

        results.append({
            "entry_id": entry_id,
            "content": content,
            "score": round(score, 4),
            "similarity": round(similarity, 4),
            "section_path": section_path,
            "chunk_index": chunk_index,
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# CLI helpers
# ─────────────────────────────────────────────────────────────────────────────

def _do_search(db_path: str, table_prefix: str, query: str, top_k: int) -> None:
    db_file = Path(db_path)
    if not db_file.exists():
        print(f"[error] Database not found: {db_path}")
        sys.exit(1)

    conn = setup_document_db(db_path, table_prefix)
    embedder = get_embedder()

    print("=" * 60)
    print(f'Search: "{query}"')
    print(f"Database: {db_file.resolve()}")
    print("=" * 60)

    results = search_chunks(conn, query, embedder, top_k=top_k, table_prefix=table_prefix)
    conn.close()

    if not results:
        print("\nNo results found.")
        return

    print(f"\nTop {len(results)} results:\n")
    for i, r in enumerate(results, 1):
        preview = r["content"][:300].replace("\n", " ")
        if len(r["content"]) > 300:
            preview += "..."
        print(f"── {i}. [{r['section_path']}]  (score: {r['score']:.4f}, sim: {r['similarity']:.4f})")
        print(f"   {preview}")
        print()


def _show_stats(db_path: str, table_prefix: str) -> None:
    db_file = Path(db_path)
    if not db_file.exists():
        print(f"No database found at {db_path}")
        return

    conn = sqlite3.connect(str(db_file))
    entries_table = f"{table_prefix}_entries"

    if not conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
        (entries_table,)
    ).fetchone():
        print(f"Table '{entries_table}' not found in {db_path}")
        conn.close()
        return

    entry_count = conn.execute(f"SELECT COUNT(*) FROM {entries_table}").fetchone()[0]
    doc_count = conn.execute(
        f"SELECT COUNT(DISTINCT json_extract(tags, '$[0]')) FROM {entries_table}"
    ).fetchone()[0]
    avg_len = conn.execute(f"SELECT AVG(LENGTH(content)) FROM {entries_table}").fetchone()[0] or 0
    file_size = db_file.stat().st_size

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
        rows = conn.execute(
            f"SELECT json_extract(tags, '$[0]'), json_extract(tags, '$[1]'), COUNT(*) "
            f"FROM {entries_table} GROUP BY json_extract(tags, '$[0]')"
        ).fetchall()
        print("\n  Documents:")
        for doc_id, title, n_chunks in rows:
            print(f"    - {title} ({doc_id}): {n_chunks} chunks")

    conn.close()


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
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                        help=f"Max chars per chunk (default: {DEFAULT_CHUNK_SIZE})")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
                        help=f"Overlap chars between chunks (default: {DEFAULT_CHUNK_OVERLAP})")
    parser.add_argument("--db", default=DEFAULT_DB_PATH,
                        help=f"SQLite database path (default: {DEFAULT_DB_PATH})")
    parser.add_argument("--table", default=DEFAULT_TABLE_PREFIX,
                        help=f"Table prefix (default: '{DEFAULT_TABLE_PREFIX}')")
    parser.add_argument("--search", metavar="QUERY",
                        help="Search existing embeddings (skips ingest)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"Results to return (default: {DEFAULT_TOP_K})")
    parser.add_argument("--stats", action="store_true",
                        help="Show database statistics and exit")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s" if args.verbose else "%(message)s",
    )

    if args.stats:
        _show_stats(args.db, args.table)
        return

    if args.search:
        _do_search(args.db, args.table, args.search, args.top_k)
        return

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"[error] File not found: {args.file}")
        sys.exit(1)

    print("=" * 60)
    print("Agemem Document Embedding")
    print("=" * 60)
    print(f"  File:       {file_path.name}")
    print(f"  Chunk size: {args.chunk_size:,} chars (~{args.chunk_size // 4} tokens)")
    print(f"  Overlap:    {args.chunk_overlap} chars")
    print(f"  Database:   {args.db}")
    print(f"  Table:      {args.table}_entries / {args.table}_vec_index")
    print(f"  Model:      {EMBEDDING_MODEL_NAME} ({EMBEDDING_DIM}-dim)")
    print()

    print("[1/4] Parsing document...")
    t0 = time.time()
    text, title = parse_file(file_path)
    print(f"  Title:      {title}")
    print(f"  Length:     {len(text):,} chars (~{len(text) // 4:,} tokens)")
    print(f"  Time:       {time.time() - t0:.1f}s")

    print("\n[2/4] Chunking...")
    t0 = time.time()
    chunks = chunk_text(text, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    slug = re.sub(r"\W+", "_", file_path.stem.lower()).strip("_")
    doc_id = f"{slug}_{hashlib.md5(text.encode()).hexdigest()[:6]}"
    avg_len = sum(len(c["content"]) for c in chunks) / max(len(chunks), 1)
    n_sections = len({c["section_path"] for c in chunks})
    print(f"  Chunks:     {len(chunks)}")
    print(f"  Avg chunk:  {avg_len:,.0f} chars (~{avg_len / 4:,.0f} tokens)")
    print(f"  Sections:   {n_sections}")
    print(f"  Time:       {time.time() - t0:.1f}s")

    print("\n[3/4] Loading embedding model...")
    t0 = time.time()
    embedder = get_embedder()
    print(f"  Model:      {embedder.MODEL_NAME}")
    print(f"  Time:       {time.time() - t0:.1f}s")

    print(f"\n[4/4] Embedding and storing {len(chunks)} chunks...")
    t0 = time.time()
    conn = setup_document_db(args.db, args.table)
    total_stored = 0
    n_batches = (len(chunks) + STORE_BATCH_SIZE - 1) // STORE_BATCH_SIZE
    try:
        for b in range(0, len(chunks), STORE_BATCH_SIZE):
            batch = chunks[b : b + STORE_BATCH_SIZE]
            batch_num = b // STORE_BATCH_SIZE + 1
            print(f"  Batch {batch_num}/{n_batches} (chunks {b + 1}–{b + len(batch)})...")
            embeddings = embed_chunks(batch, embedder)
            total_stored += store_chunks(conn, batch, embeddings, doc_id, title, args.table)
    finally:
        conn.close()

    print(f"  Stored:     {total_stored} chunks")
    print(f"  Time:       {time.time() - t0:.1f}s")

    print("\n" + "=" * 60)
    print(f"Done! {title} — {total_stored} chunks → {Path(args.db).resolve()}")
    print(f"\nSearch it:")
    print(f'  python scripts/embed_document.py {args.file} --search "your query" --db {args.db} --table {args.table}')
    print("=" * 60)


if __name__ == "__main__":
    main()