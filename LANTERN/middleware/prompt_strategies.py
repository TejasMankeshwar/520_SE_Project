"""
prompt_strategies.py
Configurable prompting techniques for LANTERN (RQ5):
- baseline: Original LANTERN prompts
- cot: Chain-of-Thought step-by-step reasoning before code/JSON output
- few_shot: Concise, high-signal examples for routing, repair, and translation
- role: Specialized expert personas with strict output contracts
- decomposition: Structured sub-task decomposition (I/O -> fault localization -> patch)
- combined: Role + Decomposition/CoT + compact few-shot guardrails
"""

import os
from typing import Tuple

SUPPORTED_PROMPT_STRATEGIES = [
    "baseline",
    "cot",
    "few_shot",
    "role",
    "decomposition",
    "combined",
]


def get_active_strategy(explicit: str = None) -> str:
    val = (explicit or os.environ.get("PROMPT_STRATEGY", "baseline")).strip().lower()
    return val if val in SUPPORTED_PROMPT_STRATEGIES else "baseline"


# ---------------------------------------------------------------------------
# Concise Few-Shot & Role Snippets (sized for 4K context on 1.5B-7B models)
# ---------------------------------------------------------------------------

DECIDE_FEW_SHOT = """Few-Shot Routing Examples:
Example 1: Source=C, Outcome=COMPILATION_ERROR (missing headers/syntax). Target="Python" (removes strict type/header boilerplate).
Example 2: Source=Python, Outcome=TIME_LIMIT_EXCEEDED or MEMORY_LIMIT_EXCEEDED. Target="C++" (fast compiled execution & low memory).
Example 3: Source=Rust, Outcome=COMPILATION_ERROR (borrow checker). Target="Python" or "Go" (simpler ownership/memory model).
"""

REPAIR_FEW_SHOT = """Few-Shot Repair Guardrails:
Example 1 (Overflow/Edge Case): In C/C++, use `long long` for large products/sums and handle `n == 0` or `k == 0` before indexing.
Example 2 (Fast/Clean I/O): Read all tokens from stdin safely (e.g. `sys.stdin.read().split()` in Python, `std::cin` in C++) without extra prompts.
"""

TRANS_FEW_SHOT = """Few-Shot Translation Idioms:
- Preserve exact stdin/stdout formatting (no extra debug text).
- Map Python `int` (arbitrary precision) to `long long` / `BigInteger` when needed, and `list` to `std::vector` in C++.
"""

ROLE_SYSTEM_PROMPTS = {
    "decide": (
        "You are a Principal Polyglot Program-Repair Architect. You diagnose why a bug failed in its "
        "source language and route it to the target language with the highest repair likelihood. "
        "Always output valid JSON: ```json{\"Target Language\": \"...\", \"Justification\": \"...\"}```."
    ),
    "repair": (
        "You are a Competitive-Programming Automated Program Repair Specialist. You diagnose edge cases, "
        "integer overflows, I/O parsing bugs, and syntax errors, and output clean, compilable code inside "
        "a single fenced code block."
    ),
    "translate": (
        "You are a Compiler-Faithful Polyglot Code Translator. You preserve exact algorithmic semantics, "
        "64-bit numeric precision, and stdin/stdout formatting across languages. Output only the translated "
        "code inside a single fenced code block."
    ),
}


def apply_decide_prompt(base_prompt: str, default_system: str, strategy: str = None) -> Tuple[str, str]:
    strat = get_active_strategy(strategy)
    if strat == "baseline":
        return default_system, base_prompt

    if strat == "cot":
        sys_p = default_system
        usr_p = (
            base_prompt
            + "\n\nThink step by step before answering:\n"
            "1. Identify the root cause of the execution outcome.\n"
            "2. Compare which allowed target language best avoids this failure mode.\n"
            "3. Summarize your reasoning in \"Justification\" and output the JSON object."
        )
        return sys_p, usr_p

    if strat == "few_shot":
        return default_system, DECIDE_FEW_SHOT + "\n" + base_prompt

    if strat == "role":
        return ROLE_SYSTEM_PROMPTS["decide"], base_prompt

    if strat == "decomposition":
        usr_p = (
            base_prompt
            + "\n\nDecompose your decision into 3 sub-tasks inside \"Justification\":\n"
            "(a) Error category (syntax/runtime/complexity/logic);\n"
            "(b) Source-language limitation;\n"
            "(c) Best unattempted target language from Scope."
        )
        return default_system, usr_p

    # combined
    usr_p = (
        DECIDE_FEW_SHOT
        + "\n"
        + base_prompt
        + "\n\nDecompose (a) error root cause, (b) source limitation, (c) best unattempted target language, "
        "then output strictly: ```json{\"Target Language\": \"...\", \"Justification\": \"...\"}```."
    )
    return ROLE_SYSTEM_PROMPTS["decide"], usr_p


def apply_repair_prompt(base_prompt: str, default_system: str, lang: str, strategy: str = None) -> Tuple[str, str]:
    strat = get_active_strategy(strategy)
    if strat == "baseline":
        return default_system, base_prompt

    if strat == "cot":
        usr_p = (
            base_prompt
            + f"\n\nFirst, briefly trace the bug root cause and edge cases in 2-4 bullet points. "
            f"Then provide the complete fixed {lang} program inside a single ```{lang.lower()} ... ``` code block."
        )
        return default_system, usr_p

    if strat == "few_shot":
        usr_p = (
            REPAIR_FEW_SHOT
            + "\n"
            + base_prompt
            + f"\nReturn the complete fixed {lang} program inside a ```{lang.lower()} ... ``` code block."
        )
        return default_system, usr_p

    if strat == "role":
        usr_p = (
            base_prompt
            + f"\nReturn only the complete, compilable {lang} program inside a ```{lang.lower()} ... ``` code block."
        )
        return ROLE_SYSTEM_PROMPTS["repair"], usr_p

    if strat == "decomposition":
        usr_p = (
            base_prompt
            + "\n\nSolve in 3 short steps:\n"
            "1. State the exact input/output contract and constraints.\n"
            "2. Pinpoint the faulty lines causing the error.\n"
            f"3. Output the complete patched {lang} code inside a ```{lang.lower()} ... ``` code block."
        )
        return default_system, usr_p

    # combined
    usr_p = (
        REPAIR_FEW_SHOT
        + "\n"
        + base_prompt
        + "\n\nFollow 3 steps: (1) check I/O & constraints, (2) locate the faulty logic, "
        f"(3) output the complete, compilable {lang} code inside a ```{lang.lower()} ... ``` code block."
    )
    return ROLE_SYSTEM_PROMPTS["repair"], usr_p


def apply_translate_prompt(base_prompt: str, source_lang: str, target_lang: str, strategy: str = None) -> Tuple[str, str]:
    strat = get_active_strategy(strategy)
    if strat == "baseline":
        return "", base_prompt

    if strat == "cot":
        usr_p = (
            base_prompt
            + f"\n\nBriefly verify how stdin/stdout, integer types, and loops map from {source_lang} to {target_lang}, "
            f"then output the complete {target_lang} code inside a ```{target_lang.lower()} ... ``` code block."
        )
        return "", usr_p

    if strat == "few_shot":
        usr_p = (
            TRANS_FEW_SHOT
            + "\n"
            + base_prompt
            + f"\nOutput the complete {target_lang} code inside a ```{target_lang.lower()} ... ``` code block."
        )
        return "", usr_p

    if strat == "role":
        return ROLE_SYSTEM_PROMPTS["translate"], (
            base_prompt + f"\nOutput the complete {target_lang} code inside a ```{target_lang.lower()} ... ``` code block."
        )

    if strat == "decomposition":
        usr_p = (
            base_prompt
            + f"\n\nSub-tasks: (1) Map {source_lang} data structures & I/O to {target_lang}; "
            f"(2) Translate logic faithfully inside a ```{target_lang.lower()} ... ``` code block."
        )
        return "", usr_p

    # combined
    usr_p = (
        TRANS_FEW_SHOT
        + "\n"
        + base_prompt
        + f"\nMap I/O & types accurately, then output the complete {target_lang} code inside a ```{target_lang.lower()} ... ``` code block."
    )
    return ROLE_SYSTEM_PROMPTS["translate"], usr_p
