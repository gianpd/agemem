# RFC Skill Detection Improvements — Agent Execution Brief
**Document type:** Implementation brief
**Phase:** Implementation
**Audience:** Agent (execution)
**Constraint:** Surgical changes only (2 files, ~40 lines), all existing tests must pass
**Output file:** `RFC_skill_detection_improvements_COMPLETED.md`

---

## 1. Objective

Implement two verified bug fixes from the RFC: (1) word-boundary matching to eliminate substring false positives in skill detection, and (2) deduplication on skill load to prevent duplicate skill injection. Changes must be surgical, preserve all existing test contracts, and include new regression tests.

---

## 2. Context

**Current bugs verified:**
- **P1 (Substring false positives)**: `core/types.py:198-214` uses `kw.lower() in user_lower` which matches substrings (e.g., "ribasso" matches "ribassamento")
- **P2 (Duplicate skill loading)**: `skills/manager.py:50-51` uses `self._skills.extend()` without dedup, causing duplicate hints when same skill_id exists in global and tenant corpus

**Implementation details from RFC:**
- S1: Replace substring check with word-boundary regex (`r'\b' + re.escape(kw.lower()) + r'\b'`)
- S2: Add dedup logic with tenant override semantics (later load wins)
- Fix scope bug: `corpus_skills` must be initialized before conditional to prevent NameError

**Test classes to preserve:**
- `TestSkillManagerDetectSkills` — single match, case insensitive, multiple matches
- `TestSkillManagerIntegration` — full workflow
- All 35 tests in `tests/test_skills.py` must continue to pass

**New test classes to add:**
- `TestSkillWordBoundary` — 5 tests for boundary matching
- `TestSkillDeduplication` — 3 tests for load dedup

---

## 3. Parallel Implementation Tasks

Execute all PARALLEL tasks concurrently. Each task modifies a single file.

| # | Task | Description | Type | Priority |
|---|------|-------------|------|----------|
| 1 | Fix word-boundary matching | Edit `core/types.py`: import `re`, modify `matches_input()` to use word-boundary regex (`r'\b' + re.escape(kw.lower()) + r'\b'`) instead of substring check. Preserve existing docstring contract. | PARALLEL | HIGH |
| 2 | Fix skill deduplication | Edit `skills/manager.py`: add dedup logic after `self._skills.extend(corpus_skills)` using dict-based tracking (skill_id -> index). Initialize `corpus_skills = []` before conditional to fix scope bug. Later load wins for tenant override. | PARALLEL | HIGH |
| 3 | Add word-boundary tests | Edit `tests/test_skills.py`: add `TestSkillWordBoundary` class with 5 tests (single word no substring, single word exact, multi-word trigger, multi-word no compound, punctuation boundary) | PARALLEL | MEDIUM |
| 4 | Add deduplication tests | Edit `tests/test_skills.py`: add `TestSkillDeduplication` class with 3 tests (dedup same skill_id, tenant override, no corpus path no error) | PARALLEL | MEDIUM |

> **Agent instruction:** Spawn one subagent per PARALLEL row. Run them simultaneously. Each subagent must verify their change does not break existing tests before marking complete. Document any test failures in `analysis_errors[]`.

---

## 4. Sequential Verification Tasks

Run after all PARALLEL tasks complete successfully.

| # | Task | Description | Type | Priority |
|---|------|-------------|------|----------|
| 5 | Run full test suite | Execute `python -m unittest tests.test_skills -v`. All 35+ existing tests must pass. New tests must pass. | SEQUENTIAL(1,2,3,4) | HIGH |
| 6 | Verify boundary cases | Manually confirm: "ribasso" does not match "ribassamento", "computo metrico" matches with punctuation, tenant skill overrides global skill. | SEQUENTIAL(5) | MEDIUM |

---

## 5. Completion Contract

The job is complete **only** when every checked item below is satisfied.

- [ ] Task 1: Word-boundary matching implemented in `core/types.py` with `re` import
- [ ] Task 2: Deduplication logic added to `skills/manager.py` with scope-safe corpus_skills
- [ ] Task 3: `TestSkillWordBoundary` class added to `tests/test_skills.py`
- [ ] Task 4: `TestSkillDeduplication` class added to `tests/test_skills.py`
- [ ] Task 5: Full test suite passes (`python -m unittest tests.test_skills -v`)
- [ ] Task 6: Manual boundary case verification complete
- [ ] Output file `RFC_skill_detection_improvements_COMPLETED.md` written with implementation summary

---

## 6. Output Structure

The output file `RFC_skill_detection_improvements_COMPLETED.md` must contain:

### 6.1 Implementation Summary
- Lines changed per file
- Key implementation decisions made

### 6.2 Test Results
```
Test Class: PASS/FAIL
- test_name: PASS/FAIL (if FAIL: error message)
```

### 6.3 Files Modified
| File | Lines Changed | Description |
|------|---------------|-------------|
| core/types.py | N | Word-boundary regex matching |
| skills/manager.py | N | Deduplication with tenant override |
| tests/test_skills.py | N | New regression tests |

### 6.4 Verification Notes
Any anomalies or observations from manual verification.

---

*Agent must complete all tasks, verify the completion contract, and write the populated document as `RFC_skill_detection_improvements_COMPLETED.md` before shutting down.*
