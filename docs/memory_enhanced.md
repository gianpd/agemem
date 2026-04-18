# AgeMem-Hybrid Enhancement Plan

## Executive Summary

This document proposes **verifiable, measurable enhancements** to AgeMem-Hybrid that respect its core design principles: inference-only operation, three-layer hybrid control architecture, minimal dependencies, and optimization for ≤500 LTM entries.

All proposed improvements maintain backward compatibility and can be incrementally adopted.

---

## Design Constraints (Non-Negotiable)

| Constraint | Rationale |
|------------|-----------|
| **Inference-only** | No RL training or fine-tuning required |
| **Three-layer architecture preserved** | System Rules → Memory Agent → Learning Score |
| **No mandatory embeddings** | Token-overlap remains default; embeddings optional |
| **≤500 LTM entries** | Target scale for current architecture |
| **Minimal dependencies** | Core functionality works without external models |

---

## 1. Enhanced Duplicate Detection

### Current State
- First N words comparison (`LTMStore._is_duplicate()`)
- Binary duplicate/not-duplicate decision
- Threshold: `DUPLICATE_WORD_THRESHOLD` (default: 5 words)

### Proposed Enhancement: Multi-Signal Duplicate Scoring

**Goal:** Reduce redundant LTM entries by 30-50% while avoiding false positives.

**Implementation:**

```python
# memory/ltm_store.py - Enhanced duplicate detection

@dataclass
class DuplicateScore:
    """Multi-signal duplicate assessment."""
    word_overlap: float      # Jaccard similarity on first N words
    tag_overlap: float       # Jaccard similarity on tags
    content_similarity: float # Token overlap on full content
    learning_score_diff: float # |existing.score - new.score|
    is_duplicate: bool       # Final decision
    action: str              # "reject", "update", "add"

def score_duplicate(self, candidate: MemoryEntry, existing: MemoryEntry) -> DuplicateScore:
    """
    Multi-signal duplicate detection.
    
    Returns DuplicateScore with recommended action:
    - "reject": Entry is redundant, skip
    - "update": Similar entry exists, update learning score
    - "add": Entry is novel, add to LTM
    """
    # Signal 1: Word overlap (existing method)
    word_overlap = self._jaccard_similarity(
        self._first_n_words(candidate.content),
        self._first_n_words(existing.content)
    )
    
    # Signal 2: Tag overlap
    tag_overlap = self._jaccard_similarity(
        set(candidate.tags),
        set(existing.tags)
    )
    
    # Signal 3: Full content token overlap
    content_similarity = self._token_overlap(
        candidate.content,
        existing.content
    )
    
    # Signal 4: Learning score difference
    learning_score_diff = abs(
        (candidate.learning_score or 0) - 
        (existing.learning_score or 0)
    )
    
    # Decision logic (configurable thresholds)
    is_duplicate = (
        word_overlap > self.config.DUPLICATE_WORD_THRESHOLD_SCORE or
        (tag_overlap > 0.8 and content_similarity > 0.7)
    )
    
    # Determine action
    if is_duplicate:
        if learning_score_diff > self.config.LTM_UPDATE_THRESHOLD:
            action = "update"  # Significant new information
        else:
            action = "reject"  # Redundant
    else:
        action = "add"
    
    return DuplicateScore(
        word_overlap=word_overlap,
        tag_overlap=tag_overlap,
        content_similarity=content_similarity,
        learning_score_diff=learning_score_diff,
        is_duplicate=is_duplicate,
        action=action
    )
```

**New Configuration Parameters:**

```python
# core/config.py additions

@dataclass
class AgememConfig:
    # ... existing fields ...
    
    # Enhanced duplicate detection
    DUPLICATE_WORD_THRESHOLD_SCORE: float = 0.7  # Word overlap threshold
    DUPLICATE_CONTENT_THRESHOLD: float = 0.6     # Full content overlap
    DUPLICATE_TAG_THRESHOLD: float = 0.8         # Tag overlap threshold
    ENABLE_MULTI_SIGNAL_DUPLICATE: bool = True   # Feature flag
```

**Measurable Success Criteria:**

| Metric | Current Baseline | Target | Measurement Method |
|--------|------------------|--------|-------------------|
| Duplicate rate | ~15-20% (estimated) | <10% | Count entries with >0.7 content overlap |
| False positive rate | Unknown | <5% | Manual review of rejected entries |
| Processing overhead | O(1) | O(1) | Benchmark add() latency |

**Test Cases:**

```python
# tests/test_agemem.py additions

def test_multi_signal_duplicate_rejection(self):
    """T29: Multi-signal duplicate detection rejects redundant entries."""
    
def test_multi_signal_duplicate_update(self):
    """T30: Similar entries with higher learning scores trigger update."""
    
def test_multi_signal_duplicate_add(self):
    """T31: Distinct entries are added despite partial overlap."""
```

---

## 2. Improved Learning Score Calibration

### Current State
- Agent self-assessment on 0-1 scale
- Drives LTM promotion (threshold: 0.65)
- No calibration or validation mechanism

### Proposed Enhancement: Calibrated Learning Score with Feedback Loop

**Goal:** Improve correlation between learning scores and actual utility (measured by retrieval frequency).

**Implementation:**

```python
# agents/learning_scorer.py - Enhanced with calibration

class CalibratedLearningScorer:
    """
    Learning scorer with post-hoc calibration.
    
    Tracks which LTM entries are actually retrieved and used,
    then adjusts future scoring based on historical accuracy.
    """
    
    def __init__(self, config: AgememConfig):
        self.config = config
        self.score_history: list[ScoreRecord] = []
        self.calibration_offset: float = 0.0
        self.calibration_scale: float = 1.0
    
    def score_turn(self, turn_content: str, context: dict) -> float:
        """Get raw learning score from agent."""
        raw_score = self._get_agent_score(turn_content, context)
        
        # Apply calibration
        calibrated = self._apply_calibration(raw_score)
        
        # Record for later analysis
        self.score_history.append(ScoreRecord(
            turn_index=context.get("turn_index"),
            raw_score=raw_score,
            calibrated_score=calibrated,
            timestamp=time.time()
        ))
        
        return calibrated
    
    def update_calibration(self, ltm_store: 'LTMStore'):
        """
        Periodically update calibration based on retrieval patterns.
        
        Entries with high learning scores that are never retrieved
        indicate over-scoring. Entries with low scores that are
        frequently retrieved indicate under-scoring.
        """
        if len(self.score_history) < self.config.CALIBRATION_MIN_SAMPLES:
            return
        
        # Analyze retrieval patterns
        retrieval_stats = self._analyze_retrieval_patterns(ltm_store)
        
        # Compute calibration adjustment
        # Positive correlation desired: high score → high retrieval
        correlation = self._compute_correlation(
            retrieval_stats.scores,
            retrieval_stats.retrieval_counts
        )
        
        if correlation < self.config.CALIBRATION_TARGET_CORRELATION:
            # Adjust calibration to improve correlation
            self._adjust_calibration(retrieval_stats)
    
    def _apply_calibration(self, raw_score: float) -> float:
        """Apply calibration transform to raw score."""
        calibrated = raw_score * self.calibration_scale + self.calibration_offset
        return max(0.0, min(1.0, calibrated))  # Clamp to [0, 1]
```

**New Configuration Parameters:**

```python
# core/config.py additions

@dataclass
class AgememConfig:
    # ... existing fields ...
    
    # Learning score calibration
    ENABLE_SCORE_CALIBRATION: bool = True
    CALIBRATION_UPDATE_INTERVAL: int = 50  # Update every N turns
    CALIBRATION_MIN_SAMPLES: int = 20      # Minimum samples before calibration
    CALIBRATION_TARGET_CORRELATION: float = 0.6  # Target score-utility correlation
```

**Measurable Success Criteria:**

| Metric | Current Baseline | Target | Measurement Method |
|--------|------------------|--------|-------------------|
| Score-retrieval correlation | Unknown | >0.6 | Pearson correlation between scores and retrieval frequency |
| LTM hit rate | Unknown | >40% | Retrieved entries / total retrievals |
| Promotion accuracy | Unknown | >70% | Promoted entries retrieved within 50 turns |

---

## 3. Enhanced Summary Quality

### Current State
- LLM-based compression of oldest messages
- No quality validation
- May lose critical information

### Proposed Enhancement: Summary Quality Scoring

**Goal:** Ensure summaries retain critical information while reducing token count.

**Implementation:**

```python
# memory/stm_context.py - Enhanced summary with quality check

class EnhancedSTMContext:
    """STM context with summary quality validation."""
    
    def summarize_oldest(self, n_messages: int = 3) -> SummaryResult:
        """
        Summarize oldest messages with quality validation.
        
        Returns SummaryResult with quality metrics.
        """
        messages_to_summarize = self.messages[:n_messages]
        
        # Generate summary
        summary_content = self._generate_summary(messages_to_summarize)
        
        # Quality check: extract key entities from original
        original_entities = self._extract_entities(messages_to_summarize)
        summary_entities = self._extract_entities(summary_content)
        
        # Compute retention rate
        entity_retention = len(summary_entities & original_entities) / max(len(original_entities), 1)
        
        # Compute compression ratio
        original_tokens = sum(self._count_tokens(m.content) for m in messages_to_summarize)
        summary_tokens = self._count_tokens(summary_content)
        compression_ratio = summary_tokens / max(original_tokens, 1)
        
        # Quality score
        quality_score = (
            entity_retention * 0.6 +           # Entity retention weight
            (1 - compression_ratio) * 0.3 +    # Compression efficiency weight
            self._coherence_score(summary_content) * 0.1  # Coherence weight
        )
        
        # If quality is too low, retry with different prompt or keep original
        if quality_score < self.config.SUMMARY_MIN_QUALITY:
            if self.config.SUMMARY_FALLBACK_TO_TRUNCATE:
                return self._truncate_instead(messages_to_summarize)
        
        return SummaryResult(
            content=summary_content,
            original_tokens=original_tokens,
            summary_tokens=summary_tokens,
            compression_ratio=compression_ratio,
            entity_retention=entity_retention,
            quality_score=quality_score,
            messages_replaced=n_messages
        )
    
    def _extract_entities(self, content) -> set[str]:
        """Extract key entities (nouns, proper nouns) from content."""
        # Simple regex-based extraction (no external dependency)
        # Can be enhanced with POS tagging if available
        import re
        words = re.findall(r'\b[A-Z][a-z]+\b|\b[a-z]{4,}\b', str(content))
        return set(w.lower() for w in words)
```

**New Configuration Parameters:**

```python
# core/config.py additions

@dataclass
class AgememConfig:
    # ... existing fields ...
    
    # Summary quality
    SUMMARY_MIN_QUALITY: float = 0.5          # Minimum quality score
    SUMMARY_FALLBACK_TO_TRUNCATE: bool = True # Fallback if quality too low
    SUMMARY_MAX_RETRIES: int = 2              # Max retry attempts
```

**Measurable Success Criteria:**

| Metric | Current Baseline | Target | Measurement Method |
|--------|------------------|--------|-------------------|
| Entity retention rate | Unknown | >80% | Key entities preserved in summary |
| Compression ratio | Unknown | 0.3-0.5 | Summary tokens / original tokens |
| Summary quality score | Unknown | >0.6 | Composite quality metric |

---

## 4. Retrieval Relevance Improvement

### Current State
- Formula: `0.5 * overlap + 0.3 * learning_score + 0.2 * recency`
- Fixed weights regardless of query type
- No query analysis

### Proposed Enhancement: Query-Adaptive Retrieval Weights

**Goal:** Improve retrieval relevance by adapting weights based on query characteristics.

**Implementation:**

```python
# memory/ltm_store.py - Query-adaptive retrieval

class QueryAnalyzer:
    """Analyze query to determine optimal retrieval weights."""
    
    def analyze(self, query: str) -> QueryProfile:
        """
        Analyze query to determine retrieval strategy.
        
        Returns QueryProfile with recommended weights.
        """
        # Detect query type
        is_factual = self._contains_entities(query)
        is_temporal = self._contains_temporal_markers(query)
        is_procedural = self._contains_action_words(query)
        
        # Determine weights based on query type
        if is_factual:
            # Factual queries: prioritize semantic overlap
            weights = RetrievalWeights(
                overlap=0.6,
                learning_score=0.2,
                recency=0.2
            )
        elif is_temporal:
            # Temporal queries: prioritize recency
            weights = RetrievalWeights(
                overlap=0.4,
                learning_score=0.2,
                recency=0.4
            )
        elif is_procedural:
            # Procedural queries: prioritize learning score (quality)
            weights = RetrievalWeights(
                overlap=0.4,
                learning_score=0.4,
                recency=0.2
            )
        else:
            # Default weights
            weights = RetrievalWeights(
                overlap=0.5,
                learning_score=0.3,
                recency=0.2
            )
        
        return QueryProfile(
            query_type=self._classify_query(query),
            weights=weights,
            is_factual=is_factual,
            is_temporal=is_temporal,
            is_procedural=is_procedural
        )
    
    def _contains_entities(self, query: str) -> bool:
        """Check if query contains entity-like words."""
        import re
        # Capitalized words or quoted phrases
        return bool(re.search(r'\b[A-Z][a-z]+\b|"[^"]+"', query))
    
    def _contains_temporal_markers(self, query: str) -> bool:
        """Check if query contains temporal markers."""
        temporal_words = {'recently', 'yesterday', 'today', 'last', 'first', 'before', 'after'}
        return any(word in query.lower() for word in temporal_words)
    
    def _contains_action_words(self, query: str) -> bool:
        """Check if query is about procedures or actions."""
        action_words = {'how', 'steps', 'process', 'procedure', 'method', 'way'}
        return any(word in query.lower() for word in action_words)


@dataclass
class RetrievalWeights:
    """Weights for retrieval scoring."""
    overlap: float
    learning_score: float
    recency: float
    
    def normalize(self):
        """Ensure weights sum to 1.0."""
        total = self.overlap + self.learning_score + self.recency
        self.overlap /= total
        self.learning_score /= total
        self.recency /= total


# Enhanced search method in LTMStore
def search_adaptive(self, query: str, top_k: int = 5, 
                    analyzer: QueryAnalyzer = None) -> list[tuple[MemoryEntry, float]]:
    """
    Search with query-adaptive weights.
    
    Falls back to default weights if analyzer not provided.
    """
    if analyzer and self.config.ENABLE_ADAPTIVE_RETRIEVAL:
        profile = analyzer.analyze(query)
        weights = profile.weights
    else:
        weights = RetrievalWeights(
            overlap=0.5,
            learning_score=0.3,
            recency=0.2
        )
    
    # Score all entries with adaptive weights
    scored = []
    query_tokens = set(query.lower().split())
    
    for entry in self.entries.values():
        overlap = self._token_overlap_score(query_tokens, entry)
        recency = self._recency_factor(entry.timestamp)
        
        final_score = (
            weights.overlap * overlap +
            weights.learning_score * entry.learning_score +
            weights.recency * recency
        )
        
        scored.append((entry, final_score))
    
    # Return top-k
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
```

**New Configuration Parameters:**

```python
# core/config.py additions

@dataclass
class AgememConfig:
    # ... existing fields ...
    
    # Adaptive retrieval
    ENABLE_ADAPTIVE_RETRIEVAL: bool = True
    RETRIEVAL_DEFAULT_OVERlap: float = 0.5
    RETRIEVAL_DEFAULT_LEARNING: float = 0.3
    RETRIEVAL_DEFAULT_RECENCY: float = 0.2
```

**Measurable Success Criteria:**

| Metric | Current Baseline | Target | Measurement Method |
|--------|------------------|--------|-------------------|
| Factual query relevance | Unknown | +15% | LLM-judged relevance score |
| Temporal query relevance | Unknown | +20% | LLM-judged relevance score |
| Overall retrieval precision | Unknown | +10% | Precision@5 measurement |

---

## 5. Memory Agent Decision Quality

### Current State
- Memory Agent invoked every N turns (default: 10)
- Produces ADD/UPDATE/DELETE recommendations
- No feedback on decision quality

### Proposed Enhancement: Memory Agent with Decision Tracking

**Goal:** Track and improve Memory Agent decision quality over time.

**Implementation:**

```python
# agents/memory_agent.py - Enhanced with decision tracking

@dataclass
class MemoryAgentDecision:
    """Record of a Memory Agent decision."""
    turn_index: int
    recommendations: list[MemoryRecommendation]
    applied: list[bool]  # Which recommendations were applied
    outcome_scores: list[float | None]  # Quality scores (filled in later)
    timestamp: float


class EnhancedMemoryAgent:
    """Memory Agent with decision quality tracking."""
    
    def __init__(self, llm: LLMClient, config: AgememConfig):
        self.llm = llm
        self.config = config
        self.decision_history: list[MemoryAgentDecision] = []
    
    def review_memory(self, stm_context: STMContext, 
                      ltm_store: LTMStore,
                      learning_scores: list[float]) -> MemoryAgentOutput:
        """
        Perform memory review with decision tracking.
        """
        turn_index = stm_context.turn_count
        
        # Get recommendations from LLM
        raw_output = self._get_llm_recommendations(
            stm_context, ltm_store, learning_scores
        )
        
        # Parse and validate
        recommendations = self._parse_recommendations(raw_output)
        
        # Record decision
        decision = MemoryAgentDecision(
            turn_index=turn_index,
            recommendations=recommendations,
            applied=[False] * len(recommendations),  # Updated later
            outcome_scores=[None] * len(recommendations),  # Updated later
            timestamp=time.time()
        )
        self.decision_history.append(decision)
        
        return MemoryAgentOutput(
            recommendations=recommendations,
            decision_id=len(self.decision_history) - 1
        )
    
    def record_outcome(self, decision_id: int, 
                       recommendation_idx: int,
                       outcome_score: float):
        """Record the outcome of a specific recommendation."""
        if 0 <= decision_id < len(self.decision_history):
            decision = self.decision_history[decision_id]
            if 0 <= recommendation_idx < len(decision.applied):
                decision.applied[recommendation_idx] = True
                decision.outcome_scores[recommendation_idx] = outcome_score
    
    def get_decision_stats(self) -> DecisionStats:
        """Get statistics on Memory Agent decision quality."""
        if not self.decision_history:
            return DecisionStats()
        
        total_recommendations = sum(
            len(d.recommendations) for d in self.decision_history
        )
        applied_recommendations = sum(
            sum(1 for a in d.applied if a) 
            for d in self.decision_history
        )
        
        # Compute average outcome score for applied recommendations
        outcome_scores = [
            score 
            for d in self.decision_history 
            for score in d.outcome_scores 
            if score is not None
        ]
        avg_outcome = sum(outcome_scores) / len(outcome_scores) if outcome_scores else 0.0
        
        return DecisionStats(
            total_decisions=len(self.decision_history),
            total_recommendations=total_recommendations,
            applied_recommendations=applied_recommendations,
            application_rate=applied_recommendations / max(total_recommendations, 1),
            average_outcome_score=avg_outcome
        )
```

**Measurable Success Criteria:**

| Metric | Current Baseline | Target | Measurement Method |
|--------|------------------|--------|-------------------|
| Recommendation application rate | Unknown | >60% | Applied / total recommendations |
| Average outcome score | Unknown | >0.7 | LLM-judged quality of applied recommendations |
| Decision latency | Unknown | <2s | Time for Memory Agent review |

---

## 6. Configuration Validation and Introspection

### Current State
- Configuration in `AgememConfig` dataclass
- No validation of threshold relationships
- No runtime introspection

### Proposed Enhancement: Validated Configuration with Health Checks

**Goal:** Prevent misconfiguration and enable runtime diagnostics.

**Implementation:**

```python
# core/config.py - Enhanced with validation

@dataclass
class AgememConfig:
    """Configuration with validation."""
    
    # ... existing fields ...
    
    def __post_init__(self):
        """Validate configuration on initialization."""
        self._validate_thresholds()
        self._validate_relationships()
    
    def _validate_thresholds(self):
        """Ensure all thresholds are in valid ranges."""
        errors = []
        
        if not 0 < self.STM_WARNING_THRESHOLD < 1:
            errors.append("STM_WARNING_THRESHOLD must be in (0, 1)")
        
        if not 0 < self.STM_CRITICAL_THRESHOLD < 1:
            errors.append("STM_CRITICAL_THRESHOLD must be in (0, 1)")
        
        if not 0 < self.LTM_PROMOTE_THRESHOLD < 1:
            errors.append("LTM_PROMOTE_THRESHOLD must be in (0, 1)")
        
        if errors:
            raise ValueError("Configuration validation failed:\n" + "\n".join(errors))
    
    def _validate_relationships(self):
        """Ensure threshold relationships are logical."""
        errors = []
        
        if self.STM_WARNING_THRESHOLD >= self.STM_CRITICAL_THRESHOLD:
            errors.append(
                f"STM_WARNING_THRESHOLD ({self.STM_WARNING_THRESHOLD}) must be "
                f"less than STM_CRITICAL_THRESHOLD ({self.STM_CRITICAL_THRESHOLD})"
            )
        
        if self.DUPLICATE_WORD_THRESHOLD_SCORE < 0 or self.DUPLICATE_WORD_THRESHOLD_SCORE > 1:
            errors.append("DUPLICATE_WORD_THRESHOLD_SCORE must be in [0, 1]")
        
        if errors:
            raise ValueError("Configuration relationship validation failed:\n" + "\n".join(errors))
    
    def health_check(self, ltm_store: 'LTMStore', 
                     stm_context: 'STMContext') -> ConfigHealthReport:
        """
        Runtime health check of configuration vs. actual usage.
        
        Identifies potential misconfigurations based on observed behavior.
        """
        warnings = []
        
        # Check if STM is consistently near warning threshold
        if stm_context.utilization_ratio > self.STM_WARNING_THRESHOLD * 0.9:
            warnings.append(
                f"STM consistently at {stm_context.utilization_ratio:.0%} utilization. "
                f"Consider increasing STM_TOKEN_LIMIT or lowering SUMMARY cadence."
            )
        
        # Check if LTM is near capacity
        if len(ltm_store.entries) > self.LTM_MAX_ENTRIES * 0.9:
            warnings.append(
                f"LTM at {len(ltm_store.entries)}/{self.LTM_MAX_ENTRIES} entries. "
                f"Consider increasing LTM_MAX_ENTRIES or enabling more aggressive pruning."
            )
        
        # Check if learning scores are consistently low
        avg_learning = ltm_store.average_learning_score()
        if avg_learning < self.LTM_PROMOTE_THRESHOLD * 0.5:
            warnings.append(
                f"Average learning score ({avg_learning:.2f}) is well below "
                f"promotion threshold ({self.LTM_PROMOTE_THRESHOLD}). "
                f"Consider lowering LTM_PROMOTE_THRESHOLD or improving learning score calibration."
            )
        
        return ConfigHealthReport(
            is_healthy=len(warnings) == 0,
            warnings=warnings,
            stm_utilization=stm_context.utilization_ratio,
            ltm_count=len(ltm_store.entries),
            ltm_capacity=self.LTM_MAX_ENTRIES
        )
```

**Measurable Success Criteria:**

| Metric | Current Baseline | Target | Measurement Method |
|--------|------------------|--------|-------------------|
| Configuration errors | Unknown | 0 | Validation catches all invalid configs |
| Misconfiguration detection | N/A | >90% | Health check identifies suboptimal configs |

---

## 7. Observability and Debugging

### Current State
- `orch.last_trace()` provides turn-level information
- Limited visibility into decision-making process

### Proposed Enhancement: Structured Logging and Metrics

**Goal:** Enable production debugging and performance monitoring.

**Implementation:**

```python
# core/telemetry.py - New module for observability

import json
import time
from dataclasses import dataclass, asdict
from typing import Any

@dataclass
class TurnMetrics:
    """Metrics for a single turn."""
    turn_index: int
    timestamp: float
    
    # STM metrics
    stm_tokens_before: int
    stm_tokens_after: int
    stm_utilization_before: float
    stm_utilization_after: float
    
    # LTM metrics
    ltm_entries_before: int
    ltm_entries_after: int
    ltm_search_results: int
    ltm_search_latency_ms: float
    
    # Operations
    ops_triggered: list[str]
    ops_successful: list[str]
    ops_failed: list[str]
    
    # Learning score
    learning_score: float | None
    learning_score_promoted: bool
    
    # Timing
    total_latency_ms: float
    llm_latency_ms: float
    memory_ops_latency_ms: float


class TelemetryCollector:
    """Collect and export metrics for observability."""
    
    def __init__(self, config: AgememConfig):
        self.config = config
        self.metrics: list[TurnMetrics] = []
        self.enabled = config.ENABLE_TELEMETRY
    
    def record_turn(self, metrics: TurnMetrics):
        """Record metrics for a turn."""
        if self.enabled:
            self.metrics.append(metrics)
    
    def export_jsonl(self, filepath: str):
        """Export metrics to JSONL file."""
        with open(filepath, 'w') as f:
            for m in self.metrics:
                f.write(json.dumps(asdict(m)) + '\n')
    
    def get_summary(self, last_n: int = 100) -> MetricsSummary:
        """Get summary statistics for recent turns."""
        recent = self.metrics[-last_n:] if self.metrics else []
        
        if not recent:
            return MetricsSummary()
        
        return MetricsSummary(
            turns_analyzed=len(recent),
            avg_stm_utilization=sum(m.stm_utilization_after for m in recent) / len(recent),
            avg_ltm_search_latency_ms=sum(m.ltm_search_latency_ms for m in recent) / len(recent),
            avg_total_latency_ms=sum(m.total_latency_ms for m in recent) / len(recent),
            promotion_rate=sum(1 for m in recent if m.learning_score_promoted) / len(recent),
            ops_failure_rate=sum(len(m.ops_failed) for m in recent) / max(sum(len(m.ops_triggered) for m in recent), 1)
        )
```

**New Configuration Parameters:**

```python
# core/config.py additions

@dataclass
class AgememConfig:
    # ... existing fields ...
    
    # Telemetry
    ENABLE_TELEMETRY: bool = True
    TELEMETRY_EXPORT_PATH: str | None = None  # None = no file export
    TELEMETRY_MAX_HISTORY: int = 10000        # Max metrics to keep in memory
```

---

## Implementation Roadmap

### Phase 1: Foundation (Week 1-2)
- [ ] Enhanced duplicate detection (Section 1)
- [ ] Configuration validation (Section 6)
- [ ] Unit tests for new functionality

### Phase 2: Quality Improvements (Week 3-4)
- [ ] Learning score calibration (Section 2)
- [ ] Summary quality scoring (Section 3)
- [ ] Integration tests

### Phase 3: Retrieval Enhancement (Week 5-6)
- [ ] Query-adaptive retrieval (Section 4)
- [ ] Memory Agent decision tracking (Section 5)
- [ ] Benchmark suite

### Phase 4: Observability (Week 7-8)
- [ ] Structured telemetry (Section 7)
- [ ] Performance optimization based on metrics
- [ ] Documentation and examples

---

## Success Metrics Summary

| Enhancement | Primary Metric | Target | Measurement |
|-------------|----------------|--------|-------------|
| Duplicate Detection | Duplicate rate | <10% | Content overlap analysis |
| Learning Score Calibration | Score-retrieval correlation | >0.6 | Pearson correlation |
| Summary Quality | Entity retention | >80% | Entity extraction comparison |
| Adaptive Retrieval | Overall precision@5 | +10% | LLM-judged relevance |
| Memory Agent Tracking | Application rate | >60% | Applied / recommended |
| Configuration Validation | Config errors | 0 | Validation tests |
| Observability | Debug time reduction | -50% | Time to diagnose issues |

---

## Backward Compatibility

All enhancements are:
1. **Feature-flagged**: Can be disabled via configuration
2. **Additive**: No changes to existing public APIs
3. **Reversible**: Can be rolled back without data loss

Default configuration preserves current behavior:
```python
ENABLE_MULTI_SIGNAL_DUPLICATE = False
ENABLE_SCORE_CALIBRATION = False
ENABLE_ADAPTIVE_RETRIEVAL = False
ENABLE_TELEMETRY = False
```

---

## Conclusion

These enhancements improve AgeMem-Hybrid while respecting its core design principles:

- ✅ **Inference-only**: No training required
- ✅ **Three-layer architecture preserved**: Enhancements work within existing layers
- ✅ **No mandatory embeddings**: Token-overlap remains default
- ✅ **≤500 entries scale**: All improvements target this scale
- ✅ **Minimal dependencies**: Core enhancements use only Python stdlib
- ✅ **Verifiable**: Every enhancement has measurable success criteria
- ✅ **Incremental**: Can be adopted one at a time

The focus is on **making the existing architecture better**, not replacing it with something fundamentally different.


Based on my read through the codebase, here are the grounded answers:

  ---
  1. Deployment model

  AgeMem is currently an embedded library, not a service. You instantiate an Orchestrator directly in your process:

  orch = Orchestrator(llm=llm, config=cfg)
  response = orch.chat(user_input)

  The Orchestrator holds all state in memory (STM + LTM stores), with optional persistence to JSON files. There's no API server, message queue, or
  multi-tenant isolation layer.

  If you want AgeMem as a callable service, you'd need to wrap it in FastAPI/Flask and add tenant isolation.

  ---
  2. Capabilities to expose

  The public surface is intentionally small:

  ┌───────────────────────┬─────────────────────────┐
  │        Method         │         Purpose         │
  ├───────────────────────┼─────────────────────────┤
  │ orch.chat(user_input) │ Main turn processing    │
  ├───────────────────────┼─────────────────────────┤
  │ orch.ltm_snapshot()   │ Inspect LTM entries     │
  ├───────────────────────┼─────────────────────────┤
  │ orch.stm_stats()      │ Context window metrics  │
  ├───────────────────────┼─────────────────────────┤
  │ orch.last_trace()     │ Debug audit log         │
  ├───────────────────────┼─────────────────────────┤
  │ orch.set_tools(tools) │ Inject tool definitions │
  └───────────────────────┴─────────────────────────┘

  The Orchestrator is the single write path to memory — all other components (MemoryAgent, LearningScorer, SystemRules) are internal and don't expose public
   APIs.

  For external agents, you'd likely expose just chat() plus read-only introspection (ltm_snapshot, stm_stats). Exposing internal components directly would
  break the encapsulation that keeps memory coherent.

  ---
  3. State handling

  Current design: one Orchestrator = one memory context. STM and LTM are instance attributes, not keyed by agent or session. From orchestrator.py:155-161:

  self._ltm = ltm_store or LTMStore(config, ...)
  self._stm = stm_context or STMContext(config=config, ...)

  There's no built-in support for:
  - Multi-tenant isolation
  - Per-agent memory namespaces
  - Session switching without restart

  If you need per-agent memory contexts, you'd either:
  - Create separate Orchestrator instances per agent (each with its own persist dir)
  - Add a tenant_id or agent_id key throughout LTMStore/STMContext

  The persistence layer (PERSIST_DIR) could support this with namespaced subdirectories, but it's not implemented.

  ---
  Implication

  AgeMem is architected as a single-agent memory substrate. To make it multi-agent aware, the main design decision is whether each agent gets:
  - Its own Orchestrator instance (isolated memory, simpler)
  - A namespaced view of shared memory (shared LTM, per-agent STM, more complex)

  Which direction are you thinking?

  Let me read the agemem repo in detail before evaluating anything.Good. Now I have the full picture — the paper, the repo README, and the enhancement plan document. Let me think carefully before writing anything.

---

Here is an honest, research-grade assessment. I'll be direct where something is wrong, weak, or genuinely valuable.

---

## Overall verdict: **Partially useful, but critically misaligned with your stated goal**

Your stated goal is a **fully-autonomous, complete agentic space in search of a long-term memory data layer**. That is a research goal about *architecture* and *autonomy*. The enhancement plan is predominantly about *tuning the internals of a single-agent, in-process, ≤500-entry keyword store*. These are different problems at different scales.

Let me go item by item.

---

### ✅ Keep: Config Validation (Section 6)

This is **unconditionally correct**. `__post_init__` validation catching `WARNING ≥ CRITICAL` and out-of-range thresholds is a one-day implementation with zero risk and zero ambiguity. The `health_check()` method is also genuinely useful for observability. **Include this exactly as written.**

---

### ✅ Keep with minor fixes: Observability / Telemetry (Section 7)

`TurnMetrics` and `TelemetryCollector` are sound. Structured JSONL export is the right primitive — it lets the swarm itself *analyse its own memory behaviour* over long runs, which is directly relevant to your research goal. One real issue: the dataclass uses `float | None` syntax which requires Python 3.10+, and `list[str]` lowercase which requires 3.9+. These are consistent with the repo's `python_requires=">=3.10"` so it's fine. **Include this.** It is the most important section for a 12-hour autonomous run — without telemetry you cannot reason about what the memory system actually did.

---

### ⚠️ Implement but simplify: Multi-Signal Duplicate Detection (Section 1)

The current first-N-words binary check is genuinely weak. The proposed `DuplicateScore` with Jaccard on words + tags + full content is a real improvement. **However**: the plan introduces `DUPLICATE_WORD_THRESHOLD_SCORE` alongside the existing `DUPLICATE_WORD_THRESHOLD` — this naming collision will create bugs. The decision tree (reject vs update vs add based on `learning_score_diff`) is also correct in principle. What to actually implement: keep the dataclass, implement the three signals, fix the naming, **drop the tag overlap** (tags are not reliably populated in the current schema and this adds a false-positive risk). Two signals (word overlap + full content overlap) are sufficient and testable.

---

### ❌ Do NOT implement as written: Learning Score Calibration (Section 2)

This is the most **dangerous** item in the document. The reasoning is:

The calibration loop adjusts future scores based on "retrieval frequency" — i.e., how often an LTM entry is retrieved in the future. But retrieval frequency in this system is itself a function of the scoring formula, which includes `learning_score`. You are proposing to calibrate the input signal (`learning_score`) based on an output metric (`retrieval_count`) that is **itself derived from that same input signal**. This is a feedback loop with no ground truth anchor. It will drift, not converge. In a 12-hour autonomous run this could cause the system to either stop promoting anything to LTM (if early entries happen not to be retrieved because queries change topic) or promote everything (if retrieval is dense early on). Neither failure is detectable without external supervision. The paper's solution to this problem is RL training with task reward — a true external signal. Without that, **calibration without a ground-truth reward signal is worse than a fixed threshold**. Skip this entirely.

---

### ⚠️ Implement the quality check, skip the retry loop: Summary Quality Scoring (Section 3)

The entity retention metric and `SummaryResult` dataclass are genuinely useful for the telemetry layer — knowing *what fraction of entities survived compression* is exactly the kind of signal you want in your JSONL export. What to skip: `SUMMARY_MAX_RETRIES = 2` means up to 3 LLM calls per summary event. In a 12-hour swarm run this will inflate cost unpredictably and add latency spikes exactly when the system is already under memory pressure (since summaries fire near the overflow threshold). The fallback-to-truncate path is correct and sufficient. Implement the scoring as a measurement tool feeding into telemetry; remove the retry loop.

---

### ⚠️ Implement but question the premise: Query-Adaptive Retrieval (Section 4)

The `QueryAnalyzer` logic is reasonable. The three weight profiles (factual → overlap-heavy, temporal → recency-heavy, procedural → learning-score-heavy) are intuitive. **The real concern** is the detection heuristics: `_contains_entities` uses `\b[A-Z][a-z]+\b` which will fire on sentence-initial words and miss ALL-CAPS entities. `_contains_temporal_markers` is a hardcoded English word list that breaks on non-English queries. For your stated goal of a *fully autonomous agentic space*, the query analyser will be run on agent-generated queries, not human queries — and agent queries tend to be longer, more structured, and less amenable to surface-level keyword detection. The right fix is simpler: **replace the three profiles with two** (recency-sensitive vs not, detected by the temporal list alone) and document the limitation. The Jaccard fallback is always available.

---

### ❌ Do NOT implement: Memory Agent Decision Tracking (Section 5)

The `MemoryAgentDecision` record and `record_outcome()` are architecturally reasonable but the `outcome_score` is never actually populated in the proposed implementation — the code shows `[None] * len(recommendations)` with no mechanism to fill it in later, because there is no external signal that maps a specific MemoryAgent recommendation to a specific outcome. This is the same root problem as Section 2: outcome measurement without ground truth. `get_decision_stats()` will always return `avg_outcome_score = 0.0` in practice. It adds ~200 lines of code for metrics that will never have meaningful values. Skip.

---

## What is actually missing for your real goal

The enhancement plan is focused entirely on *improving the existing single-process memory substrate*. Your stated goal — a fully-autonomous agentic space with a long-term memory data layer — requires things the plan doesn't mention at all:

**1. Multi-agent LTM sharing.** The repo README itself surfaces this at the end: one Orchestrator = one memory context. For a swarm, agents need either isolated Orchestrators (simplest, no cross-agent memory) or a shared LTM with per-agent STM. The enhancement plan is silent on this. This is the most structurally important gap.

**2. LTM as a durable data layer, not in-process state.** The persistence in Section 3 of your previous brief (JSON serialisation) is a start, but for a long-running autonomous swarm the LTM needs to survive sandbox container restarts, be queryable across sessions, and potentially be inspectable by the user in `./swarm-workspace/`. A flat JSON file is not a data layer — it's a checkpoint. A SQLite-backed store with a migration path to a vector DB is the right minimal step.

**3. No mechanism for agents to read each other's memories.** In the swarm, Harper, Benjamin, and Lucas each run inside the same sandbox but with separate Orchestrator instances. There is currently no cross-agent LTM retrieval. This is the actual research problem your project is trying to solve — and the enhancement plan doesn't touch it.

---

## Recommendation

Implement exactly: **Section 6 (config validation) + Section 7 (telemetry) + the measurement part of Section 3 (SummaryResult, no retries) + the two-signal version of Section 1 (word + content overlap, no tag overlap, fixed naming)**. That's ~3 days of real work, zero research risk, and direct value for a 12-hour run.

Skip entirely: **Sections 2 and 5** — they are architecturally unsound for inference-only operation without a reward signal.

Implement cautiously: **Section 4** (two weight profiles, document the heuristic limits).

Then focus the actual swarm research work on what the enhancement plan avoids: the multi-agent shared LTM architecture, because that is where your project diverges from the paper and where the novel contribution lives.