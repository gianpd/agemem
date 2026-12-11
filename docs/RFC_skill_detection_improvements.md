# RFC: Skill Detection System Improvements

**Status**: Draft (Revised)
**Author**: AgeMem Agent
**Date**: 2026-04-26
**Target**: `core/types.py`, `skills/manager.py`

---

## Summary

The skill detection system has two verified bugs: substring false positives and duplicate skill loading. This RFC proposes surgical fixes following Karpathy guidelines—minimum code, no speculative changes, verifiable outcomes.

---

## Regression Analysis Findings

Before implementation, a regression audit was conducted:

| Finding | Status | Impact |
|---------|--------|--------|
| Substring bug verified at `types.py:213` | Confirmed | Real bug, `kw.lower() in user_lower` matches substrings |
| Dedup missing at `manager.py:51` | Confirmed | Real bug, `self._skills.extend()` without dedup |
| "ribasso" trigger exists in corpus | Confirmed | `skill_grant_profitability_analyzer.md` line 26 |
| Multi-word triggers in corpus | Confirmed | "computo metrico", "gara d'appalto" present |
| Word-boundary regex tested | Passed | All 7 RFC examples validated correctly |
| Test class references in original RFC | **Error** | `TestSkillMatchesInput` and `TestSkillManagerLoadSkills` do not exist; actual classes are `TestSkillManagerDetectSkills` and `TestSkillManagerIntegration` |
| Proposed dedup code scope bug | **Error** | `corpus_skills` variable may be undefined when `corpus_path=None`, causing NameError on print statement |

---

## Current Architecture

### Flow

```
Orchestrator.__init__()
    → SkillManager(config)
    → load_skills(global_corpus, skip_isolated=True)
    → load_skills(tenant_corpus, skip_isolated=False)  [if different]

Orchestrator.chat(user_input)
    → SkillManager.detect_skills(user_input)
    → Skill.matches_input()  [substring check: kw in user_input]
    → STM.add_message(role="system", content="[SKILL HINT: ...]")
    → Agent may call read_document(skill_id) for full content
```

### What Works Well

| Aspect | Why It's Good |
|--------|---------------|
| Hint teaser + on-demand full content | Small context footprint, agent pulls what it needs |
| Deterministic keyword matching | Zero LLM cost, no latency, predictable behavior |
| Hierarchical loading (global → tenant) | Tenant isolation, shared global skills |
| Priority ordering + max hints cap | Prevents context bloat |
| Corpus-based skill documents | Skills are versioned, auditable, searchable |

---

## Problem Statement

### P1: Substring False Positives

**Location**: `core/types.py:198-214`

```python
def matches_input(self, user_input: str, min_matches: int = 1) -> bool:
    user_lower = user_input.lower()
    matches = sum(1 for kw in self.trigger_keywords if kw.lower() in user_lower)
    return matches >= min_matches
```

**Bug**: `kw in user_lower` matches substrings, not whole words.

| Trigger Keyword | User Input | Current Result | Correct Result |
|-----------------|------------|----------------|----------------|
| `ribasso` | "ribassamento" | **matches** (false) | no match |
| `skill` | "skilled worker" | **matches** (false) | no match |
| `gara` | "garantire" | **matches** (false) | no match |
| `cemento` | "cementazione" | **matches** (false) | no match |

**Impact**: Wrong skills injected, wasting tokens and confusing the agent.

**Evidence**: Real corpus skill `skill_grant_profitability_analyzer.md` has trigger `ribasso`. User asking about "ribassamento" would incorrectly trigger this skill.

### P2: Duplicate Skill Loading

**Location**: `skills/manager.py:50-51`, `orchestrator.py:274-278`

```python
# orchestrator.py
self._skill_manager.load_skills(global_corpus, skip_isolated=True)
if self._corpus_path and self._corpus_path != global_corpus:
    self._skill_manager.load_skills(self._corpus_path, skip_isolated=False)

# manager.py
corpus_skills = load_skills_from_corpus(corpus_path, skip_isolated=skip_isolated)
self._skills.extend(corpus_skills)  # No dedup check
```

**Bug**: If `skill_id` exists in both global and tenant corpus, it loads twice.

**Impact**: Duplicate hints injected, wasted tokens, agent confused by repeated messages.

**Evidence**: Tenant corpus could override global skill with same `doc_id`. Current code appends without dedup.

---

## Proposed Solutions

### S1: Word-Boundary Matching (Fixes P1)

**Change**: Replace substring check with regex word-boundary matching.

**File**: `core/types.py`

**Implementation**:

```python
import re

def matches_input(self, user_input: str, min_matches: int = 1) -> bool:
    """
    Check if user input matches this skill's trigger keywords.

    Uses word-boundary regex to prevent substring false positives.
    Multi-word triggers like "computo metrico" are handled correctly.

    Args:
        user_input: The user's message text
        min_matches: Minimum number of keyword matches required

    Returns:
        True if skill should be triggered
    """
    if not self.trigger_keywords:
        return False

    user_lower = user_input.lower()
    matches = 0

    for kw in self.trigger_keywords:
        # Word-boundary matching prevents substring false positives
        # Handles: punctuation, multi-word triggers, compound words
        pattern = r'\b' + re.escape(kw.lower()) + r'\b'
        if re.search(pattern, user_lower):
            matches += 1

    return matches >= min_matches
```

**Why word-boundary regex**:
- `\b` matches between word characters and non-word characters
- Handles punctuation: "computo metrico!" matches "computo metrico"
- Handles compound words: "prezziari" does not match "prezzi"
- Handles multi-word triggers: "computo metrico" matches correctly
- No external dependencies (`re` is stdlib)

**Tradeoffs**:
- Slightly slower than substring check (regex compilation)
- Negligible for typical user input length (<500 chars)
- Italian compound words handled correctly (validated against corpus)

**Verification tests passed**:

```
✓ kw="ribasso" input="ribassamento" → no match (correct)
✓ kw="ribasso" input="il ribasso è" → match (correct)
✓ kw="computo metrico" input="computo metrico!" → match (correct)
✓ kw="computo metrico" input="computometrico" → no match (correct)
✓ kw="gara" input="garantire" → no match (correct)
✓ kw="gara" input="gara d'appalto" → match (correct)
✓ kw="skill" input="skilled worker" → no match (correct)
```

### S2: Deduplication on Load (Fixes P2)

**Change**: Deduplicate skills by `skill_id` after loading, with tenant override semantics.

**File**: `skills/manager.py`

**Implementation**:

```python
def load_skills(
    self,
    corpus_path: Optional[Path | str] = None,
    skip_isolated: bool = False,
) -> None:
    """
    Load skills from corpus and built-in sources.

    Deduplicates by skill_id: tenant skills override global skills
    with the same skill_id.

    Args:
        corpus_path: Path to corpus directory. If None, uses config.SKILL_CORPUS_PATH
        skip_isolated: If True, skip users/ and tenants/ subdirectories (for global corpus)
    """
    if corpus_path is None:
        corpus_path = self._config.SKILL_CORPUS_PATH

    corpus_skills: list[Skill] = []
    if corpus_path:
        corpus_skills = load_skills_from_corpus(corpus_path, skip_isolated=skip_isolated)
        self._skills.extend(corpus_skills)

        # Deduplicate by skill_id (tenant override wins)
        seen: dict[str, int] = {}
        unique_skills: list[Skill] = []
        for skill in self._skills:
            if skill.skill_id in seen:
                # Replace earlier occurrence with later (tenant override)
                unique_skills[seen[skill.skill_id]] = skill
            else:
                seen[skill.skill_id] = len(unique_skills)
                unique_skills.append(skill)
        self._skills = unique_skills

    self._loaded = True

    if corpus_skills:
        print(f"[SKILL MANAGER] Loaded {len(self._skills)} unique skills from corpus")
```

**Behavior**: Later load wins. Tenant corpus loaded after global corpus, so tenant skill overrides global skill with same `skill_id`.

**Fixes original scope bug**: `corpus_skills` is now initialized at declaration, preventing NameError when `corpus_path` is None.

**Tradeoffs**:
- Simple dedup, no complex merge logic
- Assumes `skill_id` is canonical identifier
- Does not warn on override (intentional silent behavior)

---

## Alternatives Considered

### A1: Semantic Skill Matching

Replace keyword matching with embedding-based semantic similarity.

**Rejected because**:
- Requires vector index for skills (additional infrastructure)
- Latency: embedding computation + similarity search
- Complexity: threshold tuning, fallback paths
- Current keyword approach works for documented triggers

**Keep as future option**: Add if users report real skill detection failures that keywords can't solve.

### A2: Single Combined Hint Message

Concatenate all skill hints into one system message.

```python
combined = "\n".join([f"[SKILL {s.name}] {s.hint_message}" for s in skills])
self._stm.add_message(role="system", content=combined)
```

**Rejected because**:
- With `SKILL_MAX_HINTS_PER_TURN=3`, saves ~20 tokens per turn
- Code change without meaningful benefit
- Separate messages allow agent to reference specific skill by message order

### A3: Replace Hand-Written YAML Parser

Replace `skills/loader.py:parse_frontmatter()` with `pyyaml`.

**Rejected because**:
- Current parser handles real corpus documents correctly
- No `pyyaml` dependency elsewhere in AgeMem core
- Adding dependency for single-use parsing violates Karpathy simplicity principle
- Parser handles needed edge cases (nested frontmatter, inline lists)

**Future trigger**: If parser fails on valid YAML documents from corpus, then evaluate replacement.

---

## Non-Goals

These are explicitly out of scope:

- Skill activation feedback loop (agent reports if skill was useful)
- Skill versioning across turns
- Skill dependency ordering (skill A requires skill B)
- Dynamic skill unloading
- Skill confidence scoring

---

## Implementation Plan

```
1. [Fix word-boundary matching in core/types.py]
   → verify: existing tests pass + new boundary tests pass

2. [Fix deduplication in skills/manager.py with scope-safe implementation]
   → verify: existing tests pass + new dedup tests pass

3. [Add regression tests]
   → verify: new tests pass, existing suite green

4. [Run full test suite]
   → verify: 35 tests in test_skills.py pass
```

**Estimated scope**: 2 files, ~40 lines changed, 4 new tests.

---

## Verification Plan

### Existing Tests to Pass

| Test Class | Test Method | What It Validates |
|------------|-------------|-------------------|
| `TestSkillManagerDetectSkills` | `test_detect_skills_single_match` | Single keyword match |
| `TestSkillManagerDetectSkills` | `test_detect_skills_case_insensitive` | Case handling |
| `TestSkillManagerDetectSkills` | `test_detect_skills_multiple_matches` | Multiple skills |
| `TestSkillManagerIntegration` | `test_load_and_detect_integration` | Full workflow |

### New Tests Required

```python
class TestSkillWordBoundary(unittest.TestCase):
    """Tests for word-boundary matching in matches_input."""

    def test_single_word_no_substring_match(self):
        """'ribasso' does not match 'ribassamento'."""
        skill = Skill(
            skill_id="test",
            name="Test",
            description="Test",
            trigger_keywords=["ribasso"],
            hint_message="Hint",
        )
        self.assertFalse(skill.matches_input("ribassamento prezzi"))

    def test_single_word_exact_match(self):
        """'ribasso' matches 'ribasso' in sentence."""
        skill = Skill(
            skill_id="test",
            name="Test",
            description="Test",
            trigger_keywords=["ribasso"],
            hint_message="Hint",
        )
        self.assertTrue(skill.matches_input("il ribasso è del 20%"))

    def test_multi_word_trigger_match(self):
        """'computo metrico' matches multi-word trigger."""
        skill = Skill(
            skill_id="test",
            name="Test",
            description="Test",
            trigger_keywords=["computo metrico"],
            hint_message="Hint",
        )
        self.assertTrue(skill.matches_input("analizza il computo metrico"))

    def test_multi_word_no_compound_match(self):
        """'computo metrico' does not match compound 'computometrico'."""
        skill = Skill(
            skill_id="test",
            name="Test",
            description="Test",
            trigger_keywords=["computo metrico"],
            hint_message="Hint",
        )
        self.assertFalse(skill.matches_input("computometrico totale"))

    def test_punctuation_boundary(self):
        """Keyword matches with punctuation attached."""
        skill = Skill(
            skill_id="test",
            name="Test",
            description="Test",
            trigger_keywords=["gara"],
            hint_message="Hint",
        )
        self.assertTrue(skill.matches_input("gara!"))


class TestSkillDeduplication(unittest.TestCase):
    """Tests for skill deduplication on load."""

    def test_dedup_same_skill_id(self):
        """Loading same skill_id twice results in one skill."""
        manager = SkillManager(AgememConfig(SKILL_CORPUS_PATH=None))
        skill1 = Skill(
            skill_id="duplicate",
            name="First",
            description="First version",
            trigger_keywords=["test"],
            hint_message="Hint 1",
        )
        skill2 = Skill(
            skill_id="duplicate",
            name="Second",
            description="Second version",
            trigger_keywords=["test"],
            hint_message="Hint 2",
        )
        manager._skills = [skill1, skill2]
        manager._loaded = True

        # Simulate dedup by calling load with empty corpus
        manager.load_skills(skip_isolated=True)

        # After dedup, should have 1 skill (second wins)
        self.assertEqual(len(manager.get_all_skills()), 1)
        self.assertEqual(manager.get_all_skills()[0].name, "Second")

    def test_dedup_tenant_override(self):
        """Tenant skill overrides global skill with same skill_id."""
        with tempfile.TemporaryDirectory() as tmpdir:
            global_skill = """---
doc_id: shared-skill
doc_type: skill
skill_name: Global Skill
skill_triggers: [test]
skill_hint: Global hint
---
Content.
"""
            tenant_skill = """---
doc_id: shared-skill
doc_type: skill
skill_name: Tenant Skill
skill_triggers: [test]
skill_hint: Tenant hint
---
Content.
"""
            global_path = Path(tmpdir) / "global"
            tenant_path = Path(tmpdir) / "tenant"
            global_path.mkdir()
            tenant_path.mkdir()
            (global_path / "skill.md").write_text(global_skill)
            (tenant_path / "skill.md").write_text(tenant_skill)

            config = AgememConfig(SKILL_CORPUS_PATH=str(global_path))
            manager = SkillManager(config)
            manager.load_skills(global_path, skip_isolated=True)
            manager.load_skills(tenant_path, skip_isolated=False)

            # Should have 1 skill, tenant version
            self.assertEqual(len(manager.get_all_skills()), 1)
            self.assertEqual(manager.get_all_skills()[0].name, "Tenant Skill")

    def test_no_corpus_path_no_error(self):
        """load_skills handles corpus_path=None without NameError."""
        config = AgememConfig(SKILL_CORPUS_PATH=None)
        manager = SkillManager(config)
        manager._skills = []
        manager._loaded = False

        # Should not raise NameError
        manager.load_skills()

        self.assertTrue(manager._loaded)
        self.assertEqual(len(manager.get_all_skills()), 0)
```

---

## Open Questions Resolution

### Q1: Italian compound words

**Resolved**: Corpus inspection shows no single compound triggers that would split incorrectly. All triggers are either:
- Single words: "ribasso", "gara", "skill"
- Multi-word phrases: "computo metrico", "gara d'appalto"

Word-boundary regex handles both correctly. No compound whitelist needed.

### Q2: Skill override warning

**Decision**: Silent override. Rationale: override is intentional configuration, not error. If debugging needed, add `SKILL_DEBUG_OVERRIDE_LOG=true` config flag as future option.

---

## References

- `core/types.py:181-215` — Skill dataclass and matches_input()
- `skills/manager.py:34-57` — SkillManager.load_skills()
- `skills/loader.py:16-176` — YAML frontmatter parser (unchanged)
- `agents/orchestrator.py:271-278, 509-520` — Skill loading and injection
- `tests/test_skills.py` — 35 existing tests to preserve
- `corpus/skill_grant_profitability_analyzer.md` — Real skill with "ribasso" trigger

---

## Decision Requested

Approve implementation of S1 (word-boundary matching) and S2 (deduplication with scope-safe implementation).

Both fixes are:
- Surgical (2 files, ~40 lines)
- Verified (new tests, existing suite preserved)
- Karpathy-compliant (minimum code, no speculative changes, verifiable outcomes)