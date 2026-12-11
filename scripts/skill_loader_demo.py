"""
scripts/skill_loader_demo.py
────────────────────────────
Mimic the skill loading mechanism for agemem.

This script demonstrates how the system provides skills to the agent:
1. Load skills from corpus documents
2. Detect skills based on user input keywords
3. Show how skills are injected into context
"""

from pathlib import Path
from skills.loader import load_skills_from_corpus, parse_frontmatter, extract_hint_message
from skills.manager import SkillManager
from core.config import AgememConfig
from core.types import Skill
import json


def print_header(title: str) -> None:
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def print_skill_detail(skill: Skill, index: int) -> None:
    """Print detailed information about a skill."""
    print(f"\n[{index}] SKILL: {skill.name}")
    print(f"    ID: {skill.skill_id}")
    print(f"    Source: {skill.source_doc_id}")
    print(f"    Priority: {skill.priority}")
    print(f"    Triggers: {skill.trigger_keywords}")
    print(f"    Description: {skill.description[:100]}...")
    print(f"\n    HINT MESSAGE (injected to context):")
    print(f"    ┌{'─'*50}┐")
    hint_lines = skill.hint_message.split('\n')
    for line in hint_lines[:5]:  # Show first 5 lines
        truncated = line[:48] if len(line) > 48 else line
        print(f"    │ {truncated} │")
    if len(hint_lines) > 5 or len(skill.hint_message) > 240:
        print(f"    │ ... (truncated)                              │")
    print(f"    └{'─'*50}┘")


def show_context_injection(skills: list[Skill], user_input: str, config: AgememConfig) -> None:
    """Show how skills would be injected into context."""
    print_header("CONTEXT INJECTION SIMULATION")

    print(f"\nUser input: \"{user_input}\"")

    # Build mock context messages
    context_messages = []

    # 1. System prompt (always present)
    system_prompt = config.SYSTEM_PROMPT_HEADER
    context_messages.append({
        "role": "system",
        "content": system_prompt[:200] + "..." if len(system_prompt) > 200 else system_prompt,
        "is_pinned": True,
        "source": "SYSTEM_PROMPT_HEADER"
    })

    # 2. Detected skills (injected as system messages)
    for skill in skills:
        skill_content = f"[SKILL HINT: {skill.name}] {skill.hint_message}"
        context_messages.append({
            "role": "system",
            "content": skill_content[:150] + "..." if len(skill_content) > 150 else skill_content,
            "is_pinned": False,
            "source": f"SKILL: {skill.skill_id}",
            "relevance_score": config.SKILL_DEFAULT_RELEVANCE
        })

    # 3. User message
    context_messages.append({
        "role": "user",
        "content": user_input,
        "source": "USER_INPUT"
    })

    # Print the assembled context
    print("\n┌─ FINAL CONTEXT (sent to LLM) ────────────────────────────────┐")
    for i, msg in enumerate(context_messages):
        print(f"\n  MSG[{i}] role: {msg['role']}")
        if "is_pinned" in msg:
            print(f"        pinned: {msg['is_pinned']}")
        if "source" in msg:
            print(f"        source: {msg['source']}")
        if "relevance_score" in msg:
            print(f"        relevance: {msg['relevance_score']}")
        content_preview = msg['content'][:80]
        print(f"        content: \"{content_preview}...\"")

    print("\n└──────────────────────────────────────────────────────────────┘")

    # Token estimation
    total_chars = sum(len(m['content']) for m in context_messages)
    est_tokens = int(total_chars / 3.5)  # Approximate
    print(f"\nContext stats:")
    print(f"  - Total messages: {len(context_messages)}")
    print(f"  - Total chars: {total_chars}")
    print(f"  - Est. tokens: ~{est_tokens}")


def show_full_flow(user_inputs: list[str]) -> None:
    """Show the complete skill detection and injection flow."""
    config = AgememConfig()
    corpus_path = Path(config.SKILL_CORPUS_PATH or "corpus")

    print_header("STEP 1: LOADING SKILLS FROM CORPUS")
    print(f"\nCorpus path: {corpus_path}")

    # Load all skills
    skills = load_skills_from_corpus(corpus_path)

    print(f"\nFound {len(skills)} skill documents:")
    for i, skill in enumerate(skills, 1):
        print(f"  [{i}] {skill.name} (priority: {skill.priority}, triggers: {skill.trigger_keywords[:3]}...)")

    if len(skills) == 0:
        print("\n  No skills found. Showing a mock skill for demonstration:")
        # Create mock skills for demo
        mock_skills = [
            Skill(
                skill_id="skill_contract_risk_demo",
                name="Contract Risk Evaluation",
                description="Evaluates contract conditions and regulatory risk for Italian public construction tenders.",
                trigger_keywords=["contract", "risk", "gara", "appalto", "penali", "D.Lgs"],
                hint_message="When evaluating tenders, check contract conditions: payment terms, liquidated damages, price escalation clauses. Use D.Lgs. 36/2023 compliance checks.",
                source_doc_id="skill_contract_risk_86c641",
                priority=10
            ),
            Skill(
                skill_id="skill_profitability_demo",
                name="Profitability Analysis",
                description="Analyzes tender profitability and financial viability.",
                trigger_keywords=["profitabilità", "margine", "costo", "preventivo", "budget", "profit"],
                hint_message="Calculate profitability: TDC estimate, contingency reserve, risk buffer. Apply SKILL-profitability steps P-1 through P-6.",
                source_doc_id="skill_profitability_6628d7",
                priority=8
            ),
            Skill(
                skill_id="skill_computo_metrico_demo",
                name="Computo Metrico & Scheduling",
                description="Italian construction scheduling and BoQ management.",
                trigger_keywords=["computo", "metrico", "cronoprogramma", "BoQ", "schedule", "paviment", "intonaco"],
                hint_message="Use SKILLS.md productivity rates. Calculate durations with: duration_days = ceil(quantity / (daily_rate × squads)). Apply sequencing rules.",
                source_doc_id="skill_computo_metrico_e06c74",
                priority=5
            ),
        ]
        skills = mock_skills
        print(f"\n  Using {len(mock_skills)} demo skills:")
        for i, skill in enumerate(mock_skills, 1):
            print(f"  [{i}] {skill.name}")

    print_header("STEP 2: SKILL DETECTION BY USER INPUT")

    manager = SkillManager(config)
    for skill in skills:
        manager.add_skill(skill)

    for user_input in user_inputs:
        print(f"\n{'─'*50}")
        print(f"Testing: \"{user_input}\"")
        print('─'*50)

        detected = manager.detect_skills(user_input)

        if detected:
            print(f"\n  ✓ Detected {len(detected)} matching skills:")
            for skill in detected:
                matches = [kw for kw in skill.trigger_keywords if kw.lower() in user_input.lower()]
                print(f"    • {skill.name}")
                print(f"      Triggered by: {matches}")
        else:
            print("\n  ✗ No skills detected for this input")

    # Show full detail for one interaction
    print_header("STEP 3: FULL CONTEXT INTERACTION EXAMPLE")

    # Pick an input that triggers skills
    demo_input = user_inputs[0] if user_inputs else "analizza il risk del contract per questa gara"
    detected = manager.detect_skills(demo_input)

    if detected:
        print(f"\nFull skill details for: \"{demo_input}\"")
        for i, skill in enumerate(detected, 1):
            print_skill_detail(skill, i)

        show_context_injection(detected, demo_input, config)
    else:
        print(f"\nNo skills matched '{demo_input}' - using all skills for demo")
        show_context_injection(skills[:2], demo_input, config)


def main():
    """Run the skill loading demonstration."""
    print_header("AGEMEM SKILL LOADING MECHANISM DEMO")
    print("""
This script mimics how skills are loaded and injected into context.

The flow:
  1. Skills are loaded from corpus/*.md files with doc_type: skill
  2. SkillManager detects matching skills based on trigger keywords
  3. Matching skills are injected as system messages into STM context
  4. The full context (system + skills + user) is sent to the LLM
""")

    # Test inputs that should trigger different skills
    test_inputs = [
        "analizza il contract risk per questa gara di lavori pubblici",
        "calcola la profitabilità e margine del preventivo",
        "genera il cronoprogramma dal computo metrico",
        "cosa sono le penali secondo il D.Lgs 36/2023?",
        "hello world",  # Should NOT trigger any skills
    ]

    show_full_flow(test_inputs)

    print_header("SUMMARY")
    print("""
Key observations:
  • Skills are stored as markdown docs in corpus with YAML frontmatter
  • doc_type: skill marks a document as a skill
  • skill_triggers: list of keywords that activate the skill
  • skill_hint: message injected into context when skill is triggered
  • Priority determines ordering when multiple skills match
  • SKILL_MAX_HINTS_PER_TURN limits how many skills are injected
  • Skills are injected as system messages with relevance scores
""")


if __name__ == "__main__":
    main()