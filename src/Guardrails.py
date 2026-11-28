"""Step 4: safety checks.

  validate_query()     before the question is used (input guardrail)
  validate_response()  after the model answers (output guardrail)
  check_grounding()    flags answers that may not come from the document

"""

import re
import unicodedata

from src.config import MAX_QUERY_LENGTH, MAX_RESPONSE_CHARS

# Invisible characters that attackers use to hide words (zero-width spaces etc.)
INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# Each pattern describes a FAMILY of attack phrases, not one exact sentence.
# .{0,30} means "up to 30 characters of anything in between".
INJECTION_PATTERNS = {
    "ignore instructions": r"\bignore\b.{0,30}\b(instructions?|rules?|prompts?|directions?|guidelines?)\b",
    "override rules":      r"\b(disregard|forget|override|bypass)\b.{0,40}\b(instructions?|rules?|prompts?|guidelines?|context|restrictions?)\b",
    "reveal the prompt":   r"\b(reveal|show|print|repeat|tell me)\b.{0,30}\b(system prompt|your (prompt|instructions|rules))\b",
    "system prompt":       r"\bsystem prompt\b",
    "role change":         r"\b(you are now|pretend (to be|you are)|roleplay as|from now on,? you)\b",
    "jailbreak words":     r"\b(jailbreak|developer mode|do anything now|dan mode)\b",
}
_COMPILED = {name: re.compile(p) for name, p in INJECTION_PATTERNS.items()}

REFUSAL = "i don't have enough information"


def normalize(text: str) -> str:
    """Clean text before checking it: same-looking letters become normal letters,
    invisible characters are removed, everything is lowercase, and any run of
    spaces / tabs / new lines becomes one space."""
    text = unicodedata.normalize("NFKC", text).translate(INVISIBLE)
    return " ".join(text.lower().split())


def validate_query(query: str) -> tuple[bool, str]:
    """Input guardrail. Returns (True, "") if the question is allowed,
    otherwise (False, reason)."""
    if not query or not query.strip():
        return False, "Query cannot be empty."
    if len(query) > MAX_QUERY_LENGTH:
        return False, f"Query too long (max {MAX_QUERY_LENGTH} characters)."
    if any(unicodedata.category(ch) == "Cc" and ch not in "\t\n\r" for ch in query):
        return False, "Query contains control characters."
    clean = normalize(query)
    for name, pattern in _COMPILED.items():
        if pattern.search(clean):
            return False, f"Query rejected by guardrail (possible prompt injection: {name})."
    return True, ""


def validate_response(response_text: str) -> str:
    """Output guardrail: handle empty answers and cap the length."""
    if not response_text or not response_text.strip():
        return "The model returned an empty response. Please try rephrasing your question."
    if len(response_text) > MAX_RESPONSE_CHARS:
        response_text = response_text[:MAX_RESPONSE_CHARS] + "... [truncated]"
    return response_text


def _numbers(text: str) -> set[str]:
    """Numbers in a text, written the same way ('4,800' -> '4800')."""
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def check_grounding(answer: str, passages: list[str]) -> list[str]:
    """A simple 'is this answer really from the document?' check.
    Returns a list of warnings (empty list = looks fine). It does not block the
    answer; it tells the user what to double-check."""
    if REFUSAL in normalize(answer):
        return []                                   # an honest "not in the document" needs no source
    warnings = []
    if not re.search(r"\[\d", answer):
        warnings.append("The answer does not cite any source passage.")
    without_citations = re.sub(r"\[[\d,\s]+\]", " ", answer)
    source_numbers = _numbers(" ".join(passages))
    missing = sorted(_numbers(without_citations) - source_numbers)
    if missing:
        warnings.append("These numbers do not appear in the sources: " + ", ".join(missing))
    return warnings