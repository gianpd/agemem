# Agentic Read File Tool Specification

## 1. Overview

This specification defines the architecture and constraints for implementing a `read_file` tool for agentic systems. The tool must safely read document content while protecting the context window from being overwhelmed by large files.

## 2. Design Principles

### 2.1 Core Constraints

1. **Context Preservation**: Never allow unbounded content into the context window
2. **Explicit over Implicit**: Require explicit pagination for large documents
3. **Fail Predictably**: Throw errors rather than silently truncating (unless explicitly requested)
4. **Streaming for Scale**: Handle arbitrarily large files without memory issues
5. **Deduplication**: Avoid re-reading identical content already in context

### 2.2 Multi-Layer Protection Model

```
┌─────────────────────────────────────────────────────────┐
│                    Context Window                        │
├─────────────────────────────────────────────────────────┤
│ Layer 4: Per-message cap (200K chars)                    │
│ Layer 3: Per-tool-result cap (50K chars)                 │
│ Layer 2: Token limit validation (25K tokens)             │
│ Layer 1: Byte size limit (256KB default)                 │
└─────────────────────────────────────────────────────────┘
```

Each layer must be validated before content reaches the context.

---

## 3. Interface Specification

### 3.1 Input Schema

```typescript
interface ReadFileInput {
  // Required
  file_path: string;  // Absolute path to file (REQUIRED)

  // Pagination (at least one recommended for large files)
  offset?: number;    // Line number to start reading from (0-indexed, non-negative)
  limit?: number;     // Number of lines to read (positive integer)

  // Byte/Token Limits
  max_bytes?: number;           // Max output size in bytes (default: 262144)
  truncate_on_byte_limit?: boolean;  // If true, truncate instead of error

  // PDF-specific
  pages?: string;  // Page range for PDFs (e.g., "1-5", "3", "10-20")

  // Validation
  must_exist?: boolean;  // If true, throw error if file doesn't exist (default: true)
}
```

### 3.2 Output Schema

```typescript
interface ReadFileOutput {
  // Success case
  content: string;           // File content with line numbers (cat -n format)
  line_count: number;       // Total lines in file
  bytes_read: number;       // Bytes actually read
  truncated: boolean;       // True if output was limited by offset/limit

  // Metadata
  file_path: string;
  encoding: 'utf-8' | 'binary' | 'pdf';
  mime_type?: string;

  // Pagination info
  has_more: boolean;         // True if more content exists beyond limit
  next_offset?: number;      // Suggested offset for next page

  // Deduplication (when file unchanged)
  unchanged?: boolean;       // True if identical range already read
  previous_read_id?: string; // Reference to previous read
}
```

### 3.3 Error Schema

```typescript
interface ReadFileError {
  code:
    | 'file_not_found'
    | 'file_too_large'
    | 'invalid_range'
    | 'encoding_error'
    | 'permission_denied'
    | 'token_limit_exceeded';

  message: string;
  file_path: string;
  file_size?: number;       // Actual file size for context
  suggested_action?: string; // Guidance for resolution
}
```

---

## 4. Protection Mechanisms

### 4.1 Byte Size Limit (Layer 1)

**Purpose**: Prevent massive binary files from entering context.

**Default**: 256 KB (262,144 bytes)

**Behavior**:
- If `truncate_on_byte_limit=false` (default): Throw `file_too_large` error
- If `truncate_on_byte_limit=true`: Return content up to limit with `truncated=true`

**Implementation**:
```typescript
const MAX_OUTPUT_SIZE = 256 * 1024; // 256 KB

function validateByteLimit(content: Buffer, maxBytes: number, truncate: boolean): string {
  if (content.length <= maxBytes) {
    return content.toString('utf-8');
  }

  if (truncate) {
    return content.slice(0, maxBytes).toString('utf-8');
  }

  throw new FileTooLargeError({
    code: 'file_too_large',
    message: `File exceeds ${maxBytes} byte limit. Use offset/limit to read in chunks.`,
    file_size: content.length
  });
}
```

### 4.2 Token Limit Validation (Layer 2)

**Purpose**: Ensure content fits within model context constraints.

**Default**: 25,000 tokens

**Estimation Formula**: `estimated_tokens = char_count / 4`

**Implementation**:
```typescript
const MAX_OUTPUT_TOKENS = 25_000;

function validateTokenLimit(content: string, maxTokens: number): void {
  // Rough estimation first (fast)
  const estimatedTokens = content.length / 4;

  if (estimatedTokens <= maxTokens * 0.8) {
    return; // Safe margin
  }

  // Precise counting for borderline cases
  const actualTokens = countTokens(content);

  if (actualTokens > maxTokens) {
    throw new TokenLimitError({
      code: 'token_limit_exceeded',
      message: `Content would add ${actualTokens} tokens (max: ${maxTokens}). Use offset/limit.`,
      token_count: actualTokens
    });
  }
}
```

### 4.3 Per-Tool-Result Cap (Layer 3)

**Purpose**: Persist large results to disk, replace with preview.

**Default**: 50,000 characters

**Implementation**:
```typescript
const DEFAULT_MAX_RESULT_SIZE_CHARS = 50_000;

function processToolResult(content: string, maxChars: number): ToolResult {
  if (content.length <= maxChars) {
    return { content, persisted: false };
  }

  // Persist to disk
  const persistedPath = persistToTempFile(content);

  return {
    content: `[Content persisted to ${persistedPath}]`,
    persisted: true,
    persisted_path: persistedPath,
    preview: content.slice(0, 1000) + '\n...[truncated]...'
  };
}
```

### 4.4 Per-Message Cap (Layer 4)

**Purpose**: Aggregate limit across all tool results in a message.

**Default**: 200,000 characters

**Implementation**:
```typescript
const MAX_TOOL_RESULTS_PER_MESSAGE_CHARS = 200_000;

function aggregateToolResults(results: ToolResult[]): MessageContent {
  const totalChars = results.reduce((sum, r) => sum + r.content.length, 0);

  if (totalChars <= MAX_TOOL_RESULTS_PER_MESSAGE_CHARS) {
    return formatResults(results);
  }

  // Trigger compaction or persist additional results
  return compactAndPersist(results, MAX_TOOL_RESULTS_PER_MESSAGE_CHARS);
}
```

---

## 5. Streaming Reader Implementation

### 5.1 Dual-Path Strategy

**Fast Path** (files < 10 MB):
- Read entire file into memory
- Split by newlines
- Extract requested range
- ~2x faster for typical source files

**Streaming Path** (files >= 10 MB or non-regular files):
- Stream with fixed buffer size (512 KB)
- Count lines without storing
- Extract only requested range
- Handles arbitrarily large files

### 5.2 Streaming Implementation

```typescript
const FAST_PATH_THRESHOLD = 10 * 1024 * 1024; // 10 MB
const STREAM_BUFFER_SIZE = 512 * 1024; // 512 KB

async function readFileInRange(
  filePath: string,
  offset: number = 0,
  limit?: number
): Promise<ReadResult> {
  const stats = await fs.stat(filePath);

  // Determine path
  const useStreaming = stats.size >= FAST_PATH_THRESHOLD || !stats.isFile();

  if (!useStreaming) {
    return readFastPath(filePath, offset, limit);
  }

  return readStreamingPath(filePath, offset, limit);
}

async function readStreamingPath(
  filePath: string,
  offset: number,
  limit?: number
): Promise<ReadResult> {
  const stream = fs.createReadStream(filePath, {
    highWaterMark: STREAM_BUFFER_SIZE
  });

  let currentLine = 0;
  let linesCollected = 0;
  let buffer = '';
  const lines: string[] = [];

  for await (const chunk of stream) {
    buffer += chunk.toString('utf-8');

    while (buffer.includes('\n')) {
      const newlineIndex = buffer.indexOf('\n');
      const line = buffer.slice(0, newlineIndex);
      buffer = buffer.slice(newlineIndex + 1);

      // Only collect lines in range
      if (currentLine >= offset) {
        if (limit === undefined || linesCollected < limit) {
          lines.push(line);
          linesCollected++;
        } else {
          // We have enough, but continue counting for total
        }
      }

      currentLine++;
    }
  }

  // Handle last line without newline
  if (buffer.length > 0) {
    if (currentLine >= offset && (limit === undefined || linesCollected < limit)) {
      lines.push(buffer);
    }
    currentLine++;
  }

  return {
    content: formatWithLineNumbers(lines, offset),
    line_count: currentLine,
    bytes_read: Buffer.byteLength(lines.join('\n'), 'utf-8'),
    truncated: limit !== undefined && currentLine > offset + limit,
    has_more: limit !== undefined && currentLine > offset + limit,
    next_offset: limit !== undefined ? offset + limit : undefined
  };
}
```

### 5.3 Line Number Formatting

Output must include line numbers in `cat -n` format for agent reference:

```
     1	First line content
     2	Second line content
     3	Third line content
```

**Implementation**:
```typescript
function formatWithLineNumbers(lines: string[], startOffset: number): string {
  const lineNumberWidth = String(startOffset + lines.length).length;

  return lines.map((line, index) => {
    const lineNum = String(startOffset + index + 1).padStart(lineNumberWidth, ' ');
    return `${lineNum}\t${line}`;
  }).join('\n');
}
```

---

## 6. Pagination Guidelines

### 6.1 Agent Instructions

The tool description must include explicit pagination guidance:

```
When reading files:
- By default, reads up to 2000 lines starting from the beginning
- For files larger than 2000 lines, use offset and limit parameters
- offset: The line number to start reading from (0-indexed)
- limit: The number of lines to read
- Example: Read lines 500-700 with offset=500, limit=200

For large files:
- First read with small limit to understand structure
- Then use targeted offset/limit to read specific sections
- Avoid reading entire large files at once
```

### 6.2 Pagination Metadata

Every response must include pagination metadata:

```typescript
interface PaginationMetadata {
  total_lines: number;      // Total lines in file
  lines_returned: number;   // Lines in this response
  start_line: number;       // First line number (1-indexed)
  end_line: number;         // Last line number (1-indexed)
  has_more: boolean;        // More content exists after this range
  suggested_next_offset?: number;  // For sequential reading
}
```

### 6.3 Suggested Reading Patterns

**Pattern 1: Structure Discovery**
```
1. Read first 100 lines (limit=100)
2. Identify relevant section
3. Read targeted range with offset
```

**Pattern 2: Sequential Processing**
```
1. Read with limit=500
2. Check has_more flag
3. If has_more, read with next_offset
4. Repeat until has_more=false
```

**Pattern 3: Binary Search**
```
1. Get total_lines from initial read
2. Binary search with targeted offsets
3. Narrow down to relevant section
```

---

## 7. File Type Handling

### 7.1 Text Files

- Default encoding: UTF-8
- Line ending normalization: Preserve original
- BOM handling: Strip UTF-8 BOM if present

### 7.2 Binary Files

- Detect via null byte in first 8KB
- Reject with `encoding_error` (binary files not supported)
- Suggest using dedicated binary tools

### 7.3 PDF Files

- Special `pages` parameter for range-based reading
- Maximum 20 pages per request
- Extract text content, preserve structure
- Include page numbers in output

**Implementation**:
```typescript
const PDF_MAX_PAGES_PER_READ = 20;

async function readPDF(
  filePath: string,
  pageRange?: string
): Promise<ReadResult> {
  const pages = parsePageRange(pageRange); // "1-5" -> [1,2,3,4,5]

  if (pages.length > PDF_MAX_PAGES_PER_READ) {
    throw new Error(`Maximum ${PDF_MAX_PAGES_PER_READ} pages per read`);
  }

  const content = await extractPDFPages(filePath, pages);

  return {
    content: formatPDFContent(content),
    encoding: 'pdf',
    // ... metadata
  };
}
```

### 7.4 Jupyter Notebooks (.ipynb)

- Parse as JSON
- Extract cells with outputs
- Preserve cell structure in output
- Include cell types (code/markdown)

---

## 8. Deduplication Strategy

### 8.1 Read Tracking

Track previously read file ranges to avoid redundant content:

```typescript
interface ReadRecord {
  file_path: string;
  offset: number;
  limit: number | undefined;
  hash: string;        // Content hash
  timestamp: number;   // Read time
  mtime: number;       // File modification time at read
}
```

### 8.2 Deduplication Logic

```typescript
function checkDuplicate(
  filePath: string,
  offset: number,
  limit: number | undefined,
  records: ReadRecord[]
): ReadRecord | undefined {
  const currentMtime = fs.statSync(filePath).mtimeMs;

  return records.find(r =>
    r.file_path === filePath &&
    r.offset === offset &&
    r.limit === limit &&
    r.mtime === currentMtime  // File unchanged
  );
}

// On duplicate, return stub instead of content
function returnDuplicateStub(record: ReadRecord): ReadFileOutput {
  return {
    content: `[File unchanged - content already in context from previous read]`,
    unchanged: true,
    previous_read_id: record.hash,
    // ... minimal metadata
  };
}
```

---

## 9. Error Handling

### 9.1 Error Codes and Recovery Actions

| Code | Condition | Suggested Action |
|------|-----------|-----------------|
| `file_not_found` | File doesn't exist | Check path, use Glob to find files |
| `file_too_large` | Exceeds byte limit | Use offset/limit to read in chunks |
| `invalid_range` | offset > total lines | Check file size first, adjust offset |
| `encoding_error` | Binary or unsupported encoding | Use appropriate tool for file type |
| `permission_denied` | No read access | Check permissions, run with elevated privileges |
| `token_limit_exceeded` | Content exceeds token limit | Reduce limit parameter |

### 9.2 Error Response Format

```typescript
interface ErrorResponse {
  error: ReadFileError;
  context: {
    file_size?: number;
    total_lines?: number;
    requested_offset: number;
    requested_limit?: number;
  };
  suggestions: string[];  // Actionable next steps
}
```

---

## 10. Configuration

### 10.1 Configurable Limits

```typescript
interface ReadFileConfig {
  // Size limits
  maxOutputBytes: number;        // Default: 262144 (256 KB)
  maxOutputTokens: number;       // Default: 25000
  maxResultChars: number;         // Default: 50000
  maxLinesDefault: number;        // Default: 2000

  // Streaming threshold
  streamingThreshold: number;     // Default: 10485760 (10 MB)
  streamBufferSize: number;       // Default: 524288 (512 KB)

  // PDF limits
  pdfMaxPagesPerRead: number;    // Default: 20

  // Deduplication
  enableDeduplication: boolean;  // Default: true
  deduplicationTTL: number;      // Default: 300000 (5 min)
}
```

### 10.2 Environment Overrides

```bash
# Override defaults via environment
READ_FILE_MAX_BYTES=524288       # 512 KB
READ_FILE_MAX_TOKENS=50000
READ_FILE_MAX_LINES=5000
READ_FILE_STREAM_THRESHOLD=20971520  # 20 MB
```

---

## 11. Testing Requirements

### 11.1 Unit Tests

- [ ] Byte limit enforcement (truncation and error modes)
- [ ] Token limit enforcement
- [ ] Offset/limit pagination correctness
- [ ] Streaming reader with files > 10 MB
- [ ] Line number formatting accuracy
- [ ] Deduplication detection
- [ ] Error code generation

### 11.2 Integration Tests

- [ ] Read 100 GB file with targeted offset
- [ ] Sequential pagination through large file
- [ ] PDF page range extraction
- [ ] Binary file detection and rejection
- [ ] Context window limit integration

### 11.3 Edge Cases

- [ ] File with no trailing newline
- [ ] File with mixed line endings (CRLF/LF)
- [ ] File with very long lines (> 1 MB per line)
- [ ] Empty file
- [ ] File with only whitespace
- [ ] Unicode edge cases (emoji, combining characters)
- [ ] Symlink handling
- [ ] File modified between offset reads

---

## 12. Implementation Checklist

- [ ] Implement input schema validation
- [ ] Implement byte limit checking
- [ ] Implement token estimation and validation
- [ ] Implement streaming reader with dual-path strategy
- [ ] Implement line number formatting
- [ ] Implement pagination metadata
- [ ] Implement PDF support with page ranges
- [ ] Implement deduplication tracking
- [ ] Implement error handling with recovery suggestions
- [ ] Implement configuration system
- [ ] Write comprehensive tests
- [ ] Write agent-facing documentation
- [ ] Performance benchmark with large files

---

## 13. API Summary

### Quick Reference

```typescript
// Basic read
read_file({ file_path: "/path/to/file.txt" })

// Paginated read
read_file({ file_path: "/path/to/large.txt", offset: 500, limit: 100 })

// PDF page range
read_file({ file_path: "/path/to/doc.pdf", pages: "5-10" })

// With explicit limits
read_file({
  file_path: "/path/to/file.txt",
  limit: 50,
  max_bytes: 131072,
  truncate_on_byte_limit: true
})
```

### Response Structure

```typescript
// Success
{
  content: "     1\tfirst line\n     2\tsecond line\n",
  line_count: 100,
  bytes_read: 256,
  truncated: false,
  has_more: true,
  next_offset: 51
}

// Error
{
  error: {
    code: "file_too_large",
    message: "File exceeds 256KB limit",
    file_path: "/path/to/file.txt",
    file_size: 1048576
  },
  suggestions: [
    "Use offset and limit to read in chunks",
    "Example: read_file({ file_path: '...', limit: 500 })"
  ]
}
```