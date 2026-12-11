  AgeMem 5-Layer Architecture Analysis

  1. Current Architecture Map

  ┌─────────────────────┬──────────────────┬────────────────┬────────────┬────────────────────────────────────────────────────┐
  │      Component      │ Current Location │ Proposed Layer │ Confidence │                       Notes                        │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ main.py             │ /                │ Presentation   │ High       │ CLI/REPL entry point, handles user I/O             │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ example_usage.py    │ /                │ Presentation   │ High       │ Example integration code                           │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ orchestrator.py     │ agents/          │ Application    │ High       │ Central coordinator, workflow management           │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ memory_agent.py     │ agents/          │ Application    │ High       │ LLM-driven memory decisions                        │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ learning_scorer.py  │ agents/          │ Application    │ High       │ Feedback collection orchestration                  │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ response_handler.py │ agents/          │ Application    │ Medium     │ Response processing with retries                   │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ system_rules.py     │ triggers/        │ Application    │ High       │ Deterministic rule engine                          │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ types.py            │ core/            │ Domain         │ High       │ Core data structures (MemoryEntry, ContextMessage) │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ config.py           │ core/            │ Domain         │ High       │ Business thresholds and configuration              │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ llm_client.py       │ agents/          │ Infrastructure │ High       │ External API wrapper                               │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ tracing.py          │ core/            │ Infrastructure │ High       │ Logging and tracing services                       │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ query_expansion.py  │ tools/           │ Infrastructure │ High       │ Query transformation utilities                     │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ tool_registry.py    │ tools/           │ Infrastructure │ Medium     │ Tool registration (empty file)                     │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ corpus.py           │ tools/           │ Infrastructure │ Medium     │ Corpus tool definitions                            │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ web_tools.py        │ tools/           │ Infrastructure │ Medium     │ Web tool definitions                               │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ ltm_store.py        │ memory/          │ Data Access    │ High       │ LTM persistence (JSON + SQLite)                    │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ stm_context.py      │ memory/          │ Data Access    │ High       │ STM context management                             │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ embedding.py        │ memory/          │ Data Access    │ High       │ Embedding model (lazy-loaded)                      │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ vector_index.py     │ memory/          │ Data Access    │ High       │ SQLite-vec vector operations                       │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ retrieval.py        │ memory/          │ Data Access    │ High       │ Semantic retrieval logic                           │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ db_migrations.py    │ core/            │ Data Access    │ Medium     │ Database schema migrations                         │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ prompts/loader.py   │ prompts/         │ Infrastructure │ Medium     │ Prompt file loading                                │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ prompts/registry.py │ prompts/         │ Infrastructure │ Medium     │ Prompt version management                          │
  ├─────────────────────┼──────────────────┼────────────────┼────────────┼────────────────────────────────────────────────────┤
  │ skills/manager.py   │ skills/          │ Infrastructure │ Medium     │ Skill detection and injection                      │
  └─────────────────────┴──────────────────┴────────────────┴────────────┴────────────────────────────────────────────────────┘

  ---
  2. Dependency Graph Summary

  Presentation → Application: 4 dependencies
     main.py → orchestrator, llm_client, config, tracing

  Application → Domain: 6 dependencies
     orchestrator → types, config
     memory_agent → types, config
     learning_scorer → types, config
     system_rules → types, config

  Application → Infrastructure: 5 dependencies
     orchestrator → llm_client, tracing
     memory_agent → llm_client, response_handler
     learning_scorer → llm_client, response_handler

  Application → Data Access: 4 dependencies
     orchestrator → ltm_store, stm_context
     memory_agent → (via orchestrator)

  Infrastructure → Domain: 2 dependencies
     llm_client → (minimal, uses types for exceptions)
     response_handler → tracing

  Data Access → Domain: 3 dependencies
     ltm_store → types, config
     stm_context → types, config
     retrieval → types, config

  Data Access → Infrastructure: 2 dependencies
     ltm_store → query_expansion (tools)
     ltm_store → embedding (via lazy import)

  Layer Violations Detected

  ┌────────────────────────────────────────┬────────────────────────────┬─────────────────────────────────────────────────────────────────────────┐
  │               Violation                │           Files            │                               Description                               │
  ├────────────────────────────────────────┼────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ V1: Application → Data Access (direct) │ agents/orchestrator.py     │ Directly instantiates and manages LTMStore and STMContext               │
  ├────────────────────────────────────────┼────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ V2: Data Access → Infrastructure       │ memory/ltm_store.py        │ Imports tools/query_expansion.py (QueryExpander) directly               │
  ├────────────────────────────────────────┼────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ V3: Infrastructure → Data Access       │ agents/response_handler.py │ Uses core/tracing.py which is at infrastructure level                   │
  ├────────────────────────────────────────┼────────────────────────────┼─────────────────────────────────────────────────────────────────────────┤
  │ V4: Cross-cutting in Domain            │ core/db_migrations.py      │ Database migrations placed in core/ (domain) but belongs to data access │
  └────────────────────────────────────────┴────────────────────────────┴─────────────────────────────────────────────────────────────────────────┘

  ---
  3. Architecture Health Score

  Overall Score: 72/100

  ┌────────────────────────┬───────┬──────────────────────────────────────────────────────────────────┐
  │       Criterion        │ Score │                              Notes                               │
  ├────────────────────────┼───────┼──────────────────────────────────────────────────────────────────┤
  │ Dependency Direction   │ 18/25 │ Most dependencies flow downward, but 4 violations exist          │
  ├────────────────────────┼───────┼──────────────────────────────────────────────────────────────────┤
  │ Separation of Concerns │ 19/25 │ Good separation overall; some business logic in orchestrator     │
  ├────────────────────────┼───────┼──────────────────────────────────────────────────────────────────┤
  │ Layer Boundaries       │ 17/25 │ Clear module organization, but imports cross boundaries          │
  ├────────────────────────┼───────┼──────────────────────────────────────────────────────────────────┤
  │ Testability            │ 18/25 │ Good testability; agents depend on interfaces that can be mocked │
  └────────────────────────┴───────┴──────────────────────────────────────────────────────────────────┘

  ---
  4. Detailed Layer Analysis

  Presentation Layer

  Components: main.py, example_usage.py

  Strengths:
  - Clean separation of CLI concerns (Rich UI, prompt_toolkit)
  - Commands delegate entirely to Orchestrator
  - No business logic in presentation

  Issues:
  - main.py contains some orchestration (trace management) that could move to Application layer

  Application Layer

  Components: orchestrator.py, memory_agent.py, learning_scorer.py, response_handler.py, system_rules.py

  Strengths:
  - Orchestrator clearly coordinates all memory operations
  - MemoryAgent handles qualitative decisions without persistence concerns
  - SystemRules is purely deterministic and testable

  Issues:
  - Orchestrator is a "God class" (1500+ lines) - too many responsibilities
  - response_handler.py mixes application logic (retry orchestration) with infrastructure concerns (JSON parsing)
  - Direct instantiation of LTMStore/STMContext in Orchestrator violates Dependency Inversion

  Domain Layer

  Components: types.py, config.py

  Strengths:
  - Pure dataclasses with no external dependencies
  - All business rules encoded in config thresholds
  - TokenCounter is self-contained

  Issues:
  - db_migrations.py incorrectly placed in core/
  - Config imports from prompts (SYSTEM_PROMPT_HEADER property)

  Infrastructure Layer

  Components: llm_client.py, tracing.py, query_expansion.py, prompts/, skills/, tools/

  Strengths:
  - LLMClient is well-abstracted (OpenAI-compatible interface)
  - Tracing is comprehensive and non-invasive
  - Query expansion has LLM and fallback paths

  Issues:
  - llm_client.py contains substantial JSON parsing logic that could be a separate utility
  - response_handler.py duplicates some JSON repair logic from llm_client.py
  - Tools directory has inconsistent organization

  Data Access Layer

  Components: ltm_store.py, stm_context.py, embedding.py, vector_index.py, retrieval.py

  Strengths:
  - Clean CRUD interface for LTM (ADD/UPDATE/DELETE/SEARCH)
  - STM operations well-defined (FILTER/SUMMARY/RETRIEVE/force_fit)
  - Vector index abstracted behind simple functions

  Issues:
  - ltm_store.py directly imports QueryExpander (should be injected)
  - Embedding model is singleton (makes testing harder)
  - Persistence logic mixed with business logic in LTMStore

  ---
  5. Refactoring Recommendations

  High Priority (Must Fix)

  1. Extract QueryExpander from LTMStore
    - Current: ltm_store.py:43 imports QueryExpander directly
    - Fix: Inject via constructor, allowing optional dependency
    - Impact: Better testability, cleaner dependency graph
  2. Move db_migrations.py to memory/
    - Current: core/db_migrations.py
    - Target: memory/migrations.py
    - Impact: Correct layer placement
  3. Break down Orchestrator
    - Current: Single 1500+ line file
    - Target: Separate into TurnManager, MemoryCoordinator, ToolExecutor
    - Impact: Better maintainability, single responsibility

  Medium Priority (Should Fix)

  4. Extract JSON utilities to infrastructure
    - Create infrastructure/json_utils.py
    - Consolidate _repair_json, _find_json_string, extract_json from llm_client.py and response_handler.py
    - Impact: DRY principle, easier testing
  5. Introduce Repository interfaces
    - Create memory/interfaces.py with abstract LTMRepository and STMRepository
    - Have Orchestrator depend on interfaces, not concrete implementations
    - Impact: Better testability, allows alternative storage backends
  6. Separate EmbeddingModule from singleton pattern
    - Make EmbeddingModule a regular class
    - Manage singleton at application level if needed
    - Impact: Better testability, explicit dependencies

  Low Priority (Nice to Have)

  7. Document layer contracts
    - Add LAYER.md documenting what each layer should contain
    - Add import rules to prevent future violations
  8. Consolidate tools directory
    - Merge tool_registry, corpus, web_tools into clearer structure
    - Consider tools/external/ and tools/internal/

  ---
  6. Migration Plan

  Phase 1: Critical Fixes (Week 1-2)

  Week 1:
    [ ] Move db_migrations.py to memory/
    [ ] Update imports in ltm_store.py and tests
    [ ] Make QueryExpander optional in LTMStore constructor

  Week 2:
    [ ] Create memory/interfaces.py with LTMRepository, STMRepository
    [ ] Refactor Orchestrator to accept interfaces
    [ ] Update tests to use mock repositories

  Phase 2: Orchestrator Decomposition (Week 3-4)

  Week 3:
    [ ] Extract TurnManager (pre-turn, post-turn logic)
    [ ] Extract MemoryCoordinator (LTM/STM coordination)

  Week 4:
    [ ] Extract ToolExecutor (tool calling logic)
    [ ] Update Orchestrator to compose these components
    [ ] Full test suite validation

  Phase 3: Infrastructure Cleanup (Week 5-6)

  Week 5:
    [ ] Create infrastructure/json_utils.py
    [ ] Migrate JSON functions from llm_client.py and response_handler.py

  Week 6:
    [ ] Refactor EmbeddingModule to non-singleton
    [ ] Add explicit dependency injection in Orchestrator
    [ ] Documentation updates

  Phase 4: Testing & Validation (Week 7-8)

  Week 7:
    [ ] Add architecture tests (import validation)
    [ ] Integration tests for refactored components

  Week 8:
    [ ] Performance benchmarks (no regression)
    [ ] Update README with new architecture diagrams

  ---
  7. Risk Assessment

  ┌───────────────────────────────────────────┬────────────┬────────┬────────────────────────────────────────────────┐
  │                   Risk                    │ Likelihood │ Impact │                   Mitigation                   │
  ├───────────────────────────────────────────┼────────────┼────────┼────────────────────────────────────────────────┤
  │ Breaking changes in Orchestrator refactor │ Medium     │ High   │ Comprehensive test coverage before refactoring │
  ├───────────────────────────────────────────┼────────────┼────────┼────────────────────────────────────────────────┤
  │ Import cycles during layer reorganization │ Medium     │ Medium │ Incremental migration with import checks       │
  ├───────────────────────────────────────────┼────────────┼────────┼────────────────────────────────────────────────┤
  │ Performance regression from DI overhead   │ Low        │ Low    │ Benchmark before/after                         │
  ├───────────────────────────────────────────┼────────────┼────────┼────────────────────────────────────────────────┤
  │ Test suite failures during migration      │ Medium     │ Medium │ Run full test suite after each change          │
  └───────────────────────────────────────────┴────────────┴────────┴────────────────────────────────────────────────┘

  ---
  8. Summary

  AgeMem has a reasonably well-organized architecture that roughly follows layered principles. The main issues are:

  1. Orchestrator is oversized - handles too many concerns
  2. Data Access has upward dependencies - QueryExpander import in LTMStore
  3. Infrastructure logic duplication - JSON parsing in multiple places
  4. Some layer misplacements - db_migrations in core/

  The recommended approach is Incremental Migration (Option B) - gradually improving layer boundaries without a complete rewrite. This preserves the working
   system while improving maintainability.

  The codebase is small enough (~50 Python files) that a full refactor is achievable in 8 weeks if desired, but the pragmatic path is to address the
  high-priority violations first and leave the rest for future iterations.