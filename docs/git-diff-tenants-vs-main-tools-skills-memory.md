# Git Diff Analysis: `tenants` vs `main` — Tools, Skills & Memory Modules

> Generated from `git diff main...tenants` on 2026-05-27
> Covers: `tools/corpus.py`, `tools/web_tools.py`, `tools/__init__.py`, `skills/loader.py`, `skills/manager.py`, `memory/stm_context.py`, `memory/context_retrieval.py`

---

## Table of Contents

1. [tools/corpus.py — Multi-Layer Document Protection + Global Fallback](#1-toolscorpuspy--multi-layer-document-protection--global-fallback)
2. [tools/web_tools.py — Localhost Fetch Support](#2-toolsweb_toolspy--localhost-fetch-support)
3. [tools/__init__.py — Email Tools Lazy Loading](#3-tools__init__py--email-tools-lazy-loading)
4. [skills/loader.py — Dual Frontmatter Parsing + Smart Triggers](#4-skillsloaderpy--dual-frontmatter-parsing--smart-triggers)
5. [skills/manager.py — Tenant Skill Override + Dedup](#5-skillsmanagerpy--tenant-skill-override--dedup)
6. [memory/stm_context.py — Multi-Modal System Messages + Content Parts](#6-memorystm_contextpy--multi-modal-system-messages--content-parts)
7. [memory/context_retrieval.py — Batch Embedding with Caching](#7-memorycontext_retrievalpy--batch-embedding-with-caching)
8. [Summary Table](#8-summary-table)

---

## 1. `tools/corpus.py` — Multi-Layer Document Protection + Global Fallback

**File**: `tools/corpus.py`
**Delta**: ~561 lines changed (major rework)

### Motivation

In `main`, corpus tools only supported a single corpus path and had a simplistic 8000-character truncation on `read_document`. In `tenants`, the corpus system was reworked to support:

1. **Multi-tenant isolation** — each tenant gets its own corpus directory, with global fallback for shared documents.
2. **Multi-layer document protection** — 4 layers of guards against context window overflow.
3. **Pagination** — offset/limit line-based reading with `cat -n` style formatting.
4. **Streaming reader** — for documents >10MB, avoid loading entire file into memory.

### Key Changes

#### 1a. Global + Tenant Corpus Fallback

**Before (main)**:
```python
def list_documents(corpus_path=None):
    corpus = _get_corpus_path(corpus_path)   # single path
    for md_file in sorted(corpus.glob("*.md")):
        ...
```

**After (tenants)**:
```python
def _get_corpus_search_paths(corpus_path=None, global_corpus_path=None) -> list[Path]:
    """Get ordered list of corpus paths: tenant first, then global fallback."""
    primary = _get_corpus_path(corpus_path)
    search_paths = [primary]
    if global_corpus_path and global_corpus_path != primary:
        search_paths.append(global_corpus_path)
    return search_paths
```

Every function now accepts a `global_corpus_path` parameter and deduplicates by `doc_id` across the two corpora:

| Function | Change |
|----------|--------|
| `list_documents` | Searches tenant + global corpus; deduplicates by doc_id |
| `search_metadata` | Searches both; deduplicates by doc_id |
| `grep_corpus` | Searches both; deduplicates by doc_id |
| `_find_file_by_doc_id` | Searches tenant first, then global |
| `read_document` | Routes through global fallback |
| `read_lines` | Routes through global fallback |

#### 1b. Multi-Layer Document Protection

**Before (main)**:
```python
def read_document(doc_id, corpus_path=None):
    content = f.read()
    if len(content) > 8000:
        content = content[:8000] + "\n\n...[TRUNCATED at 8000 chars]..."
    return content
```

**After (tenants)** — 4 protection layers:

| Layer | Guard | Implementation | Behaviour |
|-------|-------|----------------|-----------|
| **Layer 0** | Pagination | `offset` and `limit` parameters | Default: 2000 lines, max 2000 lines |
| **Layer 1** | Byte limit | `CORPUS_READ_MAX_BYTES` (256KB default) | Error with instructions, or truncate if `truncate_on_byte_limit=True` |
| **Layer 2** | Token estimate | `CORPUS_READ_MAX_TOKENS` (25K tokens) | ~4 chars/token heuristic |
| **Layer 3** | Streaming | `CORPUS_READ_FAST_PATH_THRESHOLD` (10MB) | Line-by-line streaming, avoids OOM |

New `read_document` signature:
```python
def read_document(
    doc_id: str,
    offset: int = 0,
    limit: Optional[int] = None,
    truncate_on_byte_limit: bool = False,
    corpus_path: Optional[Path] = None,
    global_corpus_path: Optional[Path] = None,
) -> str:
```

#### 1c. `read_lines` — Byte Limit + Pagination Metadata

**Before**: Simple 75-line cap, no byte limits, no pagination hints.

**After**: Enforces byte limit, returns pagination hints with the `read_document(...)` continuation syntax:

```
📄 my-doc (lines 1-2000 of 5000) [TRUNCATED]
Next: read_document(doc_id='my-doc', offset=2000, limit=2000)

     1  First line...
     2  Second line...
```

#### 1d. New Streaming Reader

```python
def _read_document_streaming(
    target_file: Path, doc_id: str,
    offset: int, limit: int,
    truncate_on_byte_limit: bool, file_size: int,
) -> str:
```

Only activated when file size >= `CORPUS_READ_FAST_PATH_THRESHOLD`. Reads line-by-line, checks byte limit after each line, and returns partial results with `[STREAMED]` and `[BYTE-LIMITED]` markers.

#### 1e. New Config Thresholds

Added to `core/config.py`:
- `CORPUS_READ_MAX_BYTES` — byte limit per read call
- `CORPUS_READ_MAX_TOKENS` — token estimate limit
- `CORPUS_READ_DEFAULT_LINES` — default lines per read (2000)
- `CORPUS_READ_FAST_PATH_THRESHOLD` — file size threshold for streaming

#### 1f. Code Cleanup in `grep_corpus`

- Fixed `match_indices =[i for` → `match_indices = [i for` (missing space)
- Deduplication by doc_id across tenant + global corpora
- All error messages use f-strings consistently

---

## 2. `tools/web_tools.py` — Localhost Fetch Support

**File**: `tools/web_tools.py`
**Delta**: ~48 lines (+80 lines in diff)

### Motivation

In `main`, `validate_url_for_fetch` enforced strict HTTPS-only and DNS resolution for all URLs. In `tenants`, localhost URLs (`http://localhost:...`) were explicitly allowed for local OCR servers, embedding servers, and development tools.

### Key Changes

#### 2a. New `FETCH_ALLOW_LOCALHOST` Config Flag

```python
from core.config import (
    ...
    FETCH_ALLOW_LOCALHOST,  # NEW
)
```

#### 2b. New `_is_localhost()` Helper

```python
def _is_localhost(hostname: str) -> bool:
    """Check if hostname is a localhost variant."""
    hostname_lower = hostname.lower()
    if hostname_lower in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return True
    # Check if it's a 127.x.x.x IP
    try:
        addr = ipaddress.ip_address(hostname)
        if addr in ipaddress.ip_network("127.0.0.0/8"):
            return True
    except ValueError:
        pass
    return False
```

#### 2c. Relaxed Validation for Localhost

**Before**: HTTPS only, DNS resolution on all URLs.
**After**: If `FETCH_ALLOW_LOCALHOST` is true and the hostname is localhost:
- HTTP is allowed (not just HTTPS)
- DNS resolution + IP validation is skipped (no DNS rebinding risk)
- Homograph attack detection is skipped (no unicode in localhost)

```python
# Check scheme - HTTPS only (except localhost when explicitly allowed)
if parsed.scheme not in ('https', 'http'):
    return False, ...
if parsed.scheme == 'http' and not (FETCH_ALLOW_LOCALHOST and is_localhost_url):
    return False, ...

# DNS resolution (skip for localhost)
if not (FETCH_ALLOW_LOCALHOST and is_localhost_url):
    is_valid_ip, ip_error = _resolve_and_validate_host(hostname)
    ...

# Homograph check (skip for localhost)
if not is_localhost_url:
    is_homograph, reason = _is_homograph_attack(hostname)
    ...
```

---

## 3. `tools/__init__.py` — Email Tools Lazy Loading

**File**: `tools/__init__.py`
**Delta**: ~21 lines

### Motivation

New `tools/email_tools.py` module needed to be exposed through the tools package, following the same lazy-loading pattern as `web_tools` and `browser_tools`.

### Key Changes

#### 3a. New Email Exports in `__getattr__`

```python
email_exports = {
    'fetch_emails',
    'send_email',
    'reply_to_email',
    'email_tool_definitions',
}

# In __getattr__:
if name in email_exports:
    from . import email_tools
    if name == "email_tool_definitions":
        return email_tools.tool_definitions
    return getattr(email_tools, name)
```

#### 3b. Added to `__all__`

```python
__all__ = [
    ...
    # Email tools (lazy loaded)
    "fetch_emails",
    "send_email",
    "reply_to_email",
    "email_tool_definitions",
    ...
]
```

---

## 4. `skills/loader.py` — Dual Frontmatter Parsing + Smart Triggers

**File**: `skills/loader.py`
**Delta**: ~231 lines (substantial rework)

### Motivation

In `main`, skill documents often had **two** YAML frontmatter blocks — one for ingestion metadata (doc_id, doc_type, source) and one for skill definition (name, trigger_keywords, hint). The parser only handled the first block, losing the skill definition entirely.

Additionally, trigger keyword extraction from descriptions was naive (first 5 words of description), producing garbage triggers like `"of"`, `"sub-skill"`, `"full"` that matched almost any input.

### Key Changes

#### 4a. Dual Frontmatter Parsing

**Before**: Parse one `--- ... ---` block.

**After**: Parse **two** frontmatter blocks and merge skill-specific fields from the second into the first:

```python
def parse_frontmatter(content: str) -> tuple[dict, str]:
    # Parse first frontmatter block
    frontmatter = _parse_yaml_block(first_fm_text)

    # Handle nested frontmatter (common in skill documents)
    if body.strip().startswith("---"):
        nested_match = re.search(r"^---\s*\n(.*?)\n---\s*\n", body, re.DOTALL)
        if nested_match:
            nested_fm_text = nested_match.group(1)
            nested_fm = _parse_yaml_block(nested_fm_text)
            # Merge skill-specific fields from nested frontmatter
            skill_fields = [
                "name", "description", "trigger_keywords", "skill_triggers",
                "skill_name", "skill_description", "skill_hint", "skill_priority",
                "priority", "version", "author", "license", "compatibility",
            ]
            for field in skill_fields:
                if field in nested_fm and field not in frontmatter:
                    frontmatter[field] = nested_fm[field]
```

#### 4b. New `_parse_yaml_block()` — Proper YAML Subset Parser

Extracted from the old inline parser into a dedicated function. New capabilities:

| Feature | Before | After |
|---------|--------|-------|
| Multi-line lists (`- item`) | Buggy when mixed with inline values | Proper state machine |
| Inline lists (`[a, b, c]`) | Supported | Supported (unchanged) |
| Multiline strings (`>`, `\|`) | **Not supported** | New: `key: >` followed by indented lines |
| Scalar values (int/float/bool) | Supported | Supported (unchanged) |

Example of a multiline YAML string now handled:
```yaml
description: >
  This is a long description that spans
  multiple indented lines and is folded
  into a single space-separated string.
```

#### 4c. Smarter Trigger Keyword Extraction

**Before**: If no explicit `skill_triggers`, take first 5 words of description.

```python
if not trigger_keywords and description:
    trigger_keywords = description.lower().split()[:5]
```

**After**: Look for "Triggers for:" or "Triggers include:" pattern. Fallback: empty list (skills without explicit triggers don't auto-trigger).

```python
if not trigger_keywords and description:
    triggers_match = re.search(
        r'Triggers\s*(?:for|include)\s*:\s*([^.]+)',
        description, re.IGNORECASE
    )
    if triggers_match:
        triggers_text = triggers_match.group(1)
        trigger_keywords = re.findall(r'"([^"]+)"', triggers_text)
        if not trigger_keywords:
            trigger_keywords = [k.strip() for k in triggers_text.split(",") if k.strip()]
    # No fallback to "first 5 words" — that produced garbage
```

#### 4d. Other Improvements

- **New `source_path` field** on `Skill`: `source_path=str(doc_file.relative_to(corpus_path))`
- **New `skip_isolated` flag**: Skip `users/` and `tenants/` subdirectories when loading from global corpus
- **Priority field fallback**: `priority = frontmatter.get("skill_priority", frontmatter.get("priority", 0))`
- **Better main block**: Now prints each skill's ID, name, and triggers instead of raw `print(skills)`

---

## 5. `skills/manager.py` — Tenant Skill Override + Dedup

**File**: `skills/manager.py`
**Delta**: ~24 lines

### Motivation

With multi-tenant support, skills can now be defined at two levels:
- **Global corpus**: Base skills shared across all tenants
- **Tenant corpus**: Tenant-specific skills that may override global ones

The loading logic changed from simple append to **dedup + tenant-wins override**.

### Key Changes

#### 5a. Deduplication with Tenant Override Semantics

**Before**: Always appends; later loads just extend the list.
```python
def load_skills(self, corpus_path=None):
    if corpus_path:
        corpus_skills = load_skills_from_corpus(corpus_path)
        self._skills.extend(corpus_skills)
```

**After**: Deduplicates by `skill_id`; later call (tenant) replaces earlier (global).
```python
def load_skills(self, corpus_path=None, skip_isolated=False):
    if corpus_path:
        corpus_skills = load_skills_from_corpus(corpus_path, skip_isolated=skip_isolated)
    
    # Deduplication: later load wins (tenant override semantics)
    skill_index = {s.skill_id: i for i, s in enumerate(self._skills)}
    for skill in corpus_skills:
        if skill.skill_id in skill_index:
            self._skills[skill_index[skill.skill_id]] = skill  # Replace (tenant wins)
        else:
            self._skills.append(skill)  # Append new

    # Re-sort by priority after dedup
    self._skills.sort(key=lambda s: s.priority, reverse=True)
```

#### 5b. `skip_isolated` Flag

New parameter passed through to `load_skills_from_corpus()` to skip tenant/user subdirectories when loading the global corpus.

#### 5c. Fix: NameError Prevention

`corpus_skills` is now initialized to `[]` before the `if corpus_path:` block, preventing a `NameError` if `corpus_path` is falsy.

---

## 6. `memory/stm_context.py` — Multi-Modal System Messages + Content Parts

**File**: `memory/stm_context.py`
**Delta**: ~35 lines

### Motivation

The API and tenant system introduced multi-modal capabilities (images, file attachments). System messages with image content (e.g., tenant logos, diagrams) could not be merged into the single consolidated system string — they needed to stay as separate multi-modal messages.

### Key Changes

#### 6a. Multi-Modal System Message Handling

**Before**: All system messages merged into one string.
```python
for m in self._messages:
    if m.role == "system":
        system_parts.append(m.content)
```

**After**: Text-only system messages still merge; multi-modal ones stay separate.
```python
system_multimodal = []
for m in self._messages:
    if m.role == "system":
        if m.content_parts is not None:
            system_multimodal.append(m.to_openai_dict())
        else:
            system_parts.append(m.content)

result = []
if system_parts:
    result.append({"role": "system", "content": "\n\n".join(system_parts)})
result.extend(system_multimodal)
```

#### 6b. `content_parts` Support in `add_message()`

**Before**: `content` (string) only.
```python
def add_message(self, role, content=None, is_pinned=False, ...):
    if not content:
        content = ""
```

**After**: Supports `content_parts` (OpenAI-style content array) alongside `content`.
```python
def add_message(self, role, content=None, content_parts=None, is_pinned=False, ...):
    if not content and not content_parts:
        content = ""
    # Token estimation counts text parts only
    token_estimate = 0
    if content:
        token_estimate = self._tc.count(content)
    elif content_parts:
        for part in content_parts:
            if part.get("type") == "text":
                token_estimate += self._tc.count(part.get("text", ""))
```

#### 6c. Serialization / Deserialization

- **To dict**: `"content_parts": m.content_parts` included in serialization
- **From dict**: `content_parts=m.get("content_parts")` on reconstruction

---

## 7. `memory/context_retrieval.py` — Batch Embedding with Caching

**File**: `memory/context_retrieval.py`
**Delta**: ~50 lines

### Motivation

In `main`, each turn's text was embedded one at a time with `_get_or_compute_embedding()`, even when processing multiple context turns. With OCR and document embedding pipelines in `tenants`, multi-turn context retrieval became more frequent — batching dramatically reduces latency.

### Key Changes

#### 7a. Batch Processing with Cache Check

**Before**: Sequential per-text embedding, no batching.
```python
embeddings = []
for text, turn_idx in zip(texts, turn_indices):
    emb = self._get_or_compute_embedding(text, turn_idx)
    if emb is not None:
        embeddings.append(emb)
```

**After**: Two-pass — first check cache, then batch-embed all uncached texts.
```python
embeddings = []
effective_weights = []
uncached_indices = []
uncached_texts = []

# Pass 1: Check cache
for i, (text, turn_idx) in enumerate(zip(texts, turn_indices)):
    if self._config.enable_caching and turn_idx >= 0 and turn_idx in self._embedding_cache:
        embeddings.append(self._embedding_cache[turn_idx])
        effective_weights.append(weights[i])
    else:
        uncached_indices.append(i)
        uncached_texts.append(text)

# Pass 2: Batch-embed all uncached
if uncached_texts:
    try:
        batch = embed_batch(uncached_texts)
        for j, (orig_i, text, turn_idx) in enumerate(...):
            emb = batch[j]
            embeddings.append(emb)
            effective_weights.append(weights[orig_i])
            if self._config.enable_caching and turn_idx >= 0:
                self._embedding_cache[turn_idx] = emb
        self._prune_cache()
    except Exception as e:
        logger.warning(f"Batch embedding failed, falling back to sequential: {e}")
        # Fallback: sequential one-at-a-time
        ...
```

#### 7b. Fallback on Batch Failure

If `embed_batch()` fails (e.g., embedding model not initialized), falls back to the original per-text `_get_or_compute_embedding()` — graceful degradation.

#### 7c. Cache Integration

- Cached embeddings are used directly (skips API call)
- New embeddings are cached after batch computation
- `_prune_cache()` called after each batch to enforce max cache size

---

## 8. Summary Table

| Module | Lines Changed | Primary Theme | Key Architectural Impact |
|--------|--------------|---------------|-------------------------|
| **`tools/corpus.py`** | ~561 | Multi-layer document protection + global corpus fallback | Tenant corpus isolation; streaming for large files; pagination metadata |
| **`tools/web_tools.py`** | ~48 | Localhost fetch for local servers | Enables local OCR/embedding servers without HTTPS |
| **`tools/__init__.py`** | ~21 | Email tools lazy loading | New tool category (EXTERNAL) for email operations |
| **`skills/loader.py`** | ~231 | Dual frontmatter + smart triggers | Proper YAML parsing; multi-block skill docs; no garbage triggers |
| **`skills/manager.py`** | ~24 | Tenant skill override + dedup | Tenant-wins priority for skills; re-sort after dedup |
| **`memory/stm_context.py`** | ~35 | Multi-modal system messages + content_parts | Supports images/attachments in system and conversation messages |
| **`memory/context_retrieval.py`** | ~50 | Batch embedding with caching | Reduced latency for multi-turn context retrieval |

### Cross-Cutting Concerns

| Concern | How Addressed |
|---------|---------------|
| **Tenant isolation** | `global_corpus_path` in corpus functions; `skip_isolated` in skill loader; tenant-first override in skill manager |
| **Graceful degradation** | Batch embed → sequential fallback; byte limit → either error or truncate (configurable) |
| **Performance** | Streaming reader for large files; batch embedding; LRU cache for embeddings |
| **Security** | Localhost explicitly gated behind `FETCH_ALLOW_LOCALHOST` config flag |
| **Serialization** | `content_parts` added to STM serialization/deserialization; backward compatible |
