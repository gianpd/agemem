"""
core/config.py
──────────────
All tunable thresholds in one place.

Acceptance criteria addressed:
  AC-1  Context does not explode   →  STM_TOKEN_LIMIT + WARNING_THRESHOLD
  AC-2  LTM/STM managed by scores →  LTM_PROMOTE_THRESHOLD + STM_EVICT_THRESHOLD
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import os 
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# CONFIG — Agent 1 (Local Qwen)
# ─────────────────────────────────────────────────────────────
def get_env_with_fallback(new_name: str, old_name: str, default: str) -> str:
    """Get env var with fallback to old name for backward compatibility."""
    import warnings
    value = os.getenv(new_name) or os.getenv(old_name, default)
    return value

BASE_URL = get_env_with_fallback("BASE_URL", "LLAMA_HOST", "http://localhost:8080")
MODEL_NAME = get_env_with_fallback("BASE_MODEL", "LLAMA_MODEL", "qwen3.5-9b")
MAX_TOKENS = int(get_env_with_fallback("BASE_MAX_TOKENS", "LLAMA_MAX_TOKENS", "12324"))
TEMPERATURE = float(get_env_with_fallback("BASE_TEMPERATURE", "LLAMA_TEMPERATURE", "0.1"))
MAX_STEPS = int(os.getenv("LLAMA_MAX_STEPS", "50"))
SHOW_THINKING = os.getenv("SHOW_THINKING", "false").lower() == "true"
CORPUS = Path("corpus")

# ─────────────────────────────────────────────────────────────
# CONFIG — Learning Scorer (Always OpenRouter)
# ─────────────────────────────────────────────────────────────
# The learning scorer and memory management MUST use OpenRouter external API
# to ensure consistent, high-quality structured JSON output for learning feedback.
# This is separate from the main model which can be local llama.cpp.
LEARNING_SCORER_BASE_URL = os.getenv("LEARNING_SCORER_BASE_URL", "https://openrouter.ai/api")
LEARNING_SCORER_API_KEY = os.getenv("LEARNING_SCORER_API_KEY", os.getenv("OPENROUTER_API_KEY", ""))
LEARNING_SCORER_MODEL = os.getenv("LEARNING_SCORER_MODEL", "google/gemini-3.1-flash-lite")
LEARNING_SCORER_ENABLED = os.getenv("LEARNING_SCORER_ENABLED", "true").lower() == "true"

# ─────────────────────────────────────────────────────────────
# CONFIG — Agent 2 & 3 (Oracle + Archivist, External API)
# ─────────────────────────────────────────────────────────────
ORACLE_ENABLED = os.getenv("ORACLE_ENABLED", "true").lower() == "true"
ORACLE_API_KEY = os.getenv("ORACLE_API_KEY", "")
ORACLE_BASE_URL = os.getenv("ORACLE_BASE_URL", "https://api.openai.com")
ORACLE_MODEL = os.getenv("ORACLE_MODEL", "kimi-k2.5")

# ─────────────────────────────────────────────────────────────
# CONFIG — Web fetch security
# ─────────────────────────────────────────────────────────────
FETCH_ONLY_MENTIONED_URLS = os.getenv("FETCH_ONLY_MENTIONED_URLS", "true").lower() == "true"
FETCH_ALLOW_LOCALHOST = os.getenv("FETCH_ALLOW_LOCALHOST", "false").lower() == "true"

# Browser automation config
BROWSER_CDP_ENDPOINT = os.getenv("BROWSER_CDP_ENDPOINT", "")  # e.g., "http://localhost:9222"
BROWSER_CONNECT_OVER_CDP = os.getenv("BROWSER_CONNECT_OVER_CDP", "false").lower() == "true"


SLIDING_WINDOW_TURNS = 4
SUMMARY_MAX_TOKENS = 2400
TOP_FACTS_COUNT = 5

# ─────────────────────────────────────────────────────────────
# CONFIG — Context window
# ─────────────────────────────────────────────────────────────
CTX_SIZE = int(os.getenv("BASE_CTX_SIZE") or os.getenv("LLAMA_CTX_SIZE", "49152"))
CTX_REPLY_RESERVE = MAX_TOKENS
CTX_PROMPT_BUDGET = CTX_SIZE - CTX_REPLY_RESERVE
CTX_WARN_THRESHOLD = int(CTX_PROMPT_BUDGET * 0.70)
CTX_COMPACT_TRIGGER = int(CTX_PROMPT_BUDGET * 0.80)
CHARS_PER_TOKEN = 3.5
MAX_READ_LINES = 75

# ─────────────────────────────────────────────────────────────
# CONFIG — Corpus Read Protection (Multi-layer)
# ─────────────────────────────────────────────────────────────
CORPUS_READ_MAX_BYTES = int(os.getenv("CORPUS_READ_MAX_BYTES", "262144"))  # 256KB
"""Maximum output bytes for read_document. Prevents context explosion."""

CORPUS_READ_MAX_TOKENS = int(os.getenv("CORPUS_READ_MAX_TOKENS", "25000"))
"""Maximum estimated tokens for read output. Layer 2 protection."""

CORPUS_READ_DEFAULT_LINES = int(os.getenv("CORPUS_READ_DEFAULT_LINES", "2000"))
"""Default line limit when no offset/limit specified."""

CORPUS_READ_FAST_PATH_THRESHOLD = int(os.getenv("CORPUS_READ_FAST_PATH_THRESHOLD", "10485760"))  # 10MB
"""Files larger than this use streaming path to avoid memory issues."""

# ─────────────────────────────────────────────────────────────
# CONFIG — Email (IONOS IMAP/SMTP)
# ─────────────────────────────────────────────────────────────
IONOS_EMAIL = os.getenv("IONOS_EMAIL", "")
IONOS_PASSWORD = os.getenv("IONOS_PASSWORD", "")
IONOS_IMAP_HOST = os.getenv("IONOS_IMAP_HOST", "imap.ionos.com")
IONOS_IMAP_PORT = int(os.getenv("IONOS_IMAP_PORT", "993"))
IONOS_SMTP_HOST = os.getenv("IONOS_SMTP_HOST", "smtp.ionos.com")
IONOS_SMTP_PORT = int(os.getenv("IONOS_SMTP_PORT", "587"))

# ─────────────────────────────────────────────────────────────
# CONFIG — Tools
# ─────────────────────────────────────────────────────────────
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY")


@dataclass
class AgememConfig:

    # ── STM / context window ──────────────────────────────────────────────────
    STM_TOKEN_LIMIT: int = 9_000
    """Hard upper bound on tokens in the active context (excluding system prompt)."""

    STM_WARNING_THRESHOLD: float = 0.75
    """Fraction of STM_TOKEN_LIMIT at which the system starts proactive SUMMARY."""

    STM_CRITICAL_THRESHOLD: float = 0.90
    """Fraction at which the system forces FILTER before the next LLM call."""

    STM_MIN_MESSAGES: int = 4
    """Minimum messages to keep even under critical pressure (last N turns)."""

    TRACE_HISTORY_MAX: int = 200
    """Maximum TurnTrace records retained per Orchestrator; oldest are dropped first."""

    RESPONSE_METRICS_HISTORY_MAX: int = 200
    """Maximum ResponseMetrics records retained per ResponseHandler."""

    INTROSPECTION_DECISION_HISTORY_MAX: int = 200
    """Maximum retrieval decisions retained in the introspection decision history."""

    # ── LTM store ─────────────────────────────────────────────────────────────
    LTM_MAX_ENTRIES: int = 500000
    """Maximum entries in the LTM store before least-scored entries are pruned."""

    LTM_ENTRY_MAX_CHARS: int = 5000
    """Maximum characters per LTM entry. Larger content is truncated."""

    LTM_PROMOTE_THRESHOLD: float = 0.65
    """LearningFeedback.score >= this value triggers LTM ADD candidacy."""

    LTM_UPDATE_THRESHOLD: float = 0.50
    """Score above this updates an existing similar LTM entry instead of adding."""

    LTM_SIMILARITY_WORDS: int = 6
    """Number of leading content words used for naive duplicate detection."""

    LTM_DEDUP_THRESHOLD: float = 0.92
    """Cosine similarity threshold for semantic duplicate detection when embeddings enabled.

    Two entries with similarity >= this value are considered duplicates.
    Only used when semantic search is enabled.
    """

    LTM_DEDUP_OVERLAP_THRESHOLD: float = 0.7
    """Jaccard overlap threshold for duplicate detection in overlap-only mode.

    Two entries with Jaccard similarity >= this value are considered duplicates.
    Only used when semantic search is disabled. This threshold balances:
    - False positives: too low, distinct facts may collapse (e.g., "Python for data" vs "Python for web")
    - False negatives: too high, near-duplicates may be stored separately

    Note: Overlap-only dedup cannot detect paraphrases that share few tokens.
    Enable semantic search for robust paraphrase detection.
    """

    # SEMANTIC_SEARCH: Semantic search configuration
    ENABLE_SEMANTIC_SEARCH: bool = True
    """Enable semantic search using vector embeddings for LTM retrieval."""

    SEMANTIC_DB_FILENAME: str = "ltm_semantic.db"
    """Filename for SQLite database with vector index within PERSIST_DIR."""

    SEMANTIC_EMBEDDING_MODEL: str = "Qwen/Qwen3-Embedding-0.6B"
    """Embedding model to use for semantic search."""

    SEMANTIC_EMBEDDING_DIM: int = 1024
    """Dimension of embeddings from the configured model."""

    SEMANTIC_RETRIEVAL_MULTIPLIER: int = 3
    """Multiplier for broad-pass retrieval (top_k * this value) before re-ranking."""

    SEMANTIC_RECENCY_DECAY_RATE: float = 0.01
    """Rate of recency decay for re-ranking (higher = faster decay)."""

    # ── STM eviction / FILTER ─────────────────────────────────────────────────
    STM_EVICT_THRESHOLD: float = 0.30
    """relevance_score <= this makes a message a FILTER candidate."""

    STM_MEMORY_PIN_THRESHOLD: float = 0.75
    """Minimum semantic similarity for a retrieved LTM entry to be pinned in STM.
    Entries below this threshold are still injected but can be evicted by filter()."""

    STM_SUMMARY_WINDOW: int = 8
    """Number of recent non-pinned messages the SUMMARY operation compresses."""

    # ── Trigger: system rule ──────────────────────────────────────────────────
    TRIGGER_EVERY_N_TURNS: int = 5
    """Every N turns the system forces a memory-agent review cycle."""

    TRIGGER_IDLE_SECONDS: float = 0.0
    """Unused in inference-only; kept for future async extension."""

    # ── Learning Scorer (External API) ────────────────────────────────────────
    LEARNING_SCORER_MODEL: str = "google/gemini-3.1-flash-lite"
    """Model used for learning score calculation and context summarization.

    Uses a different model than the main agent to reduce cost and leverage
    models optimized for structured JSON output and summarization tasks.
    """

    LEARNING_SCORER_MAX_TOKENS: int = 1024
    """Max tokens for learning scorer model."""

    LEARNING_SCORER_BASE_URL: str = "https://openrouter.ai/api"
    """Base URL for learning scorer API - always external (OpenRouter)."""

    LEARNING_SCORER_API_KEY: str = ""
    """API key for learning scorer - OpenRouter API key."""

    LEARNING_SCORER_ENABLED: bool = True
    """Whether the learning scorer is enabled. Disable if no OpenRouter key available."""

    # ── Learning-score collection ─────────────────────────────────────────────
    LEARNING_SCORE_PROMPT_EVERY_N: int = 3
    """Ask the agent for a LearningFeedback every N turns."""

    LEARNING_SCORE_THRESHOLD_IMMEDIATE: float = 0.8
    """If agent self-reports >= this score, skip the N-turn cadence and act now."""

    # ── Memory agent ──────────────────────────────────────────────────────────
    MEMORY_AGENT_MODEL: str = "google/gemini-3.1-flash-lite"
    """Model used by the dedicated MemoryAgent.  Can differ from main model."""

    MEMORY_AGENT_MAX_TOKENS: int = 1024

    # ── LLM client defaults ───────────────────────────────────────────────────
    DEFAULT_MODEL: str = "google/gemini-3.1-flash-lite"
    DEFAULT_MAX_TOKENS: int = 12479
    DEFAULT_TEMPERATURE: float = 0.2

    # ── Persistence ──────────────────────────────────────────────────────────
    PERSIST_DIR: Optional[str] = "agent_memory"
    """Directory for persistent storage. Set to None to disable persistence.

    Coherence note: This MUST match the default in main.py's LTM_PERSIST_PATH.
    Both LTM and STM are stored in this directory:
    - {PERSIST_DIR}/ltm_store.json  (LTM entries)
    - {PERSIST_DIR}/stm_context.json (STM context)
    """

    LTM_PERSIST_FILENAME: str = "ltm_store.json"
    """Filename for LTM store persistence within PERSIST_DIR.

    WARNING: This path must be kept in sync with main.py's LTM_PERSIST_PATH
    environment variable. If you change one, change the other.
    """

    STM_PERSIST_FILENAME: str = "stm_context.json"
    """Filename for STM context persistence within PERSIST_DIR."""

    # ── Skills ───────────────────────────────────────────────────────────────
    SKILL_DETECTION_ENABLED: bool = True
    """Enable automatic skill detection based on keywords."""

    SKILL_MAX_HINTS_PER_TURN: int = 3
    """Maximum number of skill hints to inject per turn."""

    SKILL_DEFAULT_RELEVANCE: float = 0.6
    """Default relevance score for skill hint messages."""

    SKILL_TRIGGER_MIN_MATCHES: int = 2
    """Minimum keyword matches required to trigger a skill.

    Set to 2 to reduce false positives. A single common-word match (e.g.,
    "contract" in isolation) should not fire a domain-specific skill.
    """

    SKILL_CORPUS_PATH: Optional[str] = "corpus"
    """Path to corpus directory for loading skill documents."""

    # ── Prompt Registry ───────────────────────────────────────────────────────
    PROMPT_REGISTRY_DIR: Optional[str] = None
    """Directory for prompt registry files. If None, uses default prompts/prompts/."""

    # ── External API Keys ─────────────────────────────────────────────────────
    alpha_api_key: str = field(default_factory=lambda: os.getenv("ALPHA_VANTAGE_API_KEY", ""))
    """Alpha Vantage API key for commodity price data."""

    # ── MCP servers ───────────────────────────────────────────────────────────
    MCP_ENABLED: bool = field(
        default_factory=lambda: os.getenv("MCP_ENABLED", "false").lower() in ("true", "1", "yes")
    )
    """Offer the tools of the operator-managed MCP catalog to the model."""

    MCP_CATALOG: str = field(
        default_factory=lambda: os.getenv("MCP_CATALOG", "mcp_servers/catalog.yaml")
    )
    """Path to the MCP catalog (relative paths resolve against the repo root)."""

    # ── Query Expansion ───────────────────────────────────────────────────────
    ENABLE_QUERY_EXPANSION: bool = False
    """Enable query expansion for LTM retrieval. Opt-in, safe default."""

    QUERY_EXPANSION_N_VARIANTS: int = 3
    """Total queries including original. Default: 3 (original + 2 variants)."""

    QUERY_EXPANSION_USE_NER_HINTS: bool = True
    """Inject GLiNER entities into expansion prompt for better grounding."""

    QUERY_EXPANSION_TIMEOUT_MS: int = 15000
    """LLM timeout in milliseconds before falling back to regex expansion."""

    QUERY_EXPANSION_FALLBACK_TRANSFORMS: list[str] = field(
        default_factory=lambda: ["nominalize", "add_how_to"]
    )
    """Enabled fallback transform names when LLM is unavailable."""

    QUERY_EXPANSION_ACRONYM_DICT: dict[str, str] = field(
        default_factory=dict
    )
    """User-supplied acronym expansion dictionary, e.g. {"LTM": "long term memory"}."""

    # ── Context-Aware LTM Retrieval ────────────────────────────────────────────
    CONTEXT_AWARE_RETRIEVAL: bool = True
    """Enable context-aware LTM retrieval using conversation window."""

    CONTEXT_WINDOW_SIZE: int = 3
    """Number of recent turns to include in context window."""

    CONTEXT_CURRENT_QUERY_WEIGHT: float = 0.50
    """Weight for current query in context embedding (0.0-1.0)."""

    CONTEXT_PREVIOUS_TURN_WEIGHT: float = 0.30
    """Weight for previous turn in context embedding."""

    CONTEXT_TURN_BEFORE_WEIGHT: float = 0.15
    """Weight for turn-before-previous in context embedding."""

    CONTEXT_OLDEST_TURN_WEIGHT: float = 0.05
    """Weight for oldest turn in context window."""

    CONTEXT_MIN_SIMILARITY_THRESHOLD: float = 0.65
    """Minimum similarity score to include an LTM entry in context-aware retrieval."""

    CONTEXT_FALLBACK_TO_QUERY_ONLY: bool = True
    """If True, falls back to query-only search when context-aware returns no results."""

    # ── LTM Introspection (Self-Management Toolkit) ────────────────────────────
    DRIFT_LOW_THRESHOLD: float = 0.3
    """Topic drift score below this indicates low drift (stable conversation)."""

    DRIFT_MEDIUM_THRESHOLD: float = 0.7
    """Topic drift score between low and this indicates medium drift."""

    CONFIDENCE_HIGH_THRESHOLD: float = 0.8
    """Confidence score above this indicates high confidence (no retrieval needed)."""

    CONFIDENCE_LOW_THRESHOLD: float = 0.5
    """Confidence score below this indicates low confidence (retrieval recommended)."""

    RETRIEVAL_READINESS_MIN_SCORE: float = 0.6
    """Minimum composite score to consider agent 'ready' for LTM retrieval."""

    RETRIEVAL_MAX_RETRIES: int = 2
    """Maximum retry attempts for retrieval refinement to prevent infinite loops."""

    VALIDATION_COVERAGE_THRESHOLD: float = 0.6
    """Minimum coverage score for validated LTM batch to be considered sufficient."""

    COMPRESSION_TOKEN_THRESHOLD: int = 8000
    """Token count threshold above which compression is strongly recommended."""

    @property
    def SYSTEM_PROMPT_HEADER(self) -> str:
        """Get the main system prompt from the registry."""
        # Lazy import to avoid circular dependency
        from prompts import get_main_system_prompt
        try:
            return get_main_system_prompt()
        except Exception:
            # Fallback to minimal prompt if registry fails
            return "You are AgeMem, an intelligent assistant with memory capabilities."



# Singleton-style default config; callers can replace it.
DEFAULT_CONFIG = AgememConfig()


def get_settings() -> AgememConfig:
    """Get the default configuration settings."""
    return DEFAULT_CONFIG
