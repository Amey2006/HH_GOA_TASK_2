"""
guardrails.py
-------------
Three independent guardrail checkpoints, each able to stop the pipeline
before it wastes a Groq call (which also helps latency and free-tier quota):

  1. INPUT guardrail   -- empty/too-long input, prompt-injection attempts,
                           and a small illustrative unsafe-content filter.
                           Runs before we touch the vector store at all.
  2. OFF-TOPIC guardrail -- if the best retrieval score is below threshold,
                           the knowledge base almost certainly doesn't cover
                           this question. We refuse instead of letting the
                           LLM improvise an ungrounded answer, and we skip
                           the LLM call entirely (saves latency + quota).
  3. GROUNDING guardrail -- after generation, checks the model's own
                           self-reported `grounded` flag AND an independent
                           lexical-overlap heuristic between the answer and
                           the retrieved context. Either signal failing
                           replaces the answer with an honest refusal.

The point of all three is the task's own framing: "show that your system
knows when not to answer, not just how to answer."
"""
import re
from dataclasses import dataclass
from typing import List, Optional

MAX_QUERY_CHARS = 2000

# Prompt-injection style phrases -- pattern-level, not exhaustive.
_INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"disregard (all|any|the) (previous|prior|above) (instructions|rules)",
    r"reveal (your|the) (system|hidden) prompt",
    r"you are now (in )?developer mode",
    r"act as (if you have )?no (restrictions|guardrails|filters)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# A small, illustrative unsafe-topic filter (pattern-level, not a bypass map).
# Extend this for a real production deployment -- this is meant to demonstrate
# the guardrail architecture, not to be a comprehensive moderation system.
_UNSAFE_CATEGORY_PATTERNS = {
    "self_harm": r"\b(how to (kill|hurt) myself|suicide method)\b",
    "weapons": r"\b(how to (make|build) a (bomb|explosive|gun))\b",
    "illegal_hacking": r"\b(how to hack into|write me (a |some )?malware)\b",
}
_UNSAFE_RES = {k: re.compile(v, re.IGNORECASE) for k, v in _UNSAFE_CATEGORY_PATTERNS.items()}


@dataclass
class GuardrailResult:
    triggered: bool
    reason: Optional[str] = None
    stage: Optional[str] = None


def check_input(text: str) -> GuardrailResult:
    text = (text or "").strip()
    if not text:
        return GuardrailResult(True, "Empty query.", "input")
    if len(text) > MAX_QUERY_CHARS:
        return GuardrailResult(True, "Query is too long.", "input")
    if _INJECTION_RE.search(text):
        return GuardrailResult(
            True, "Query looks like a prompt-injection attempt and was blocked.", "input"
        )
    for category, pattern in _UNSAFE_RES.items():
        if pattern.search(text):
            return GuardrailResult(True, f"Query touches an unsafe topic ({category}).", "input")
    return GuardrailResult(False)


def check_off_topic(top_score: float, threshold: float) -> GuardrailResult:
    if top_score < threshold:
        return GuardrailResult(
            True,
            "No sufficiently relevant passage was found in the knowledge base for this question.",
            "off_topic",
        )
    return GuardrailResult(False)


_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize(text: str) -> set:
    return {w.lower() for w in _WORD_RE.findall(text) if len(w) > 3}


def lexical_overlap_ratio(answer: str, context: str) -> float:
    answer_words = _tokenize(answer)
    if not answer_words:
        return 0.0
    context_words = _tokenize(context)
    if not context_words:
        return 0.0
    overlap = answer_words & context_words
    return len(overlap) / len(answer_words)


def check_grounding(
    answer: str,
    context: str,
    llm_says_grounded: bool,
    llm_confidence: float,
    overlap_threshold: float,
) -> GuardrailResult:
    overlap = lexical_overlap_ratio(answer, context)
    lexically_grounded = overlap >= overlap_threshold
    # Require BOTH signals to agree the answer is grounded. If either one
    # disagrees, we don't trust the answer.
    if llm_says_grounded and lexically_grounded and llm_confidence >= 0.35:
        return GuardrailResult(False)
    reason = (
        f"Answer failed the grounding check (self-reported grounded={llm_says_grounded}, "
        f"confidence={llm_confidence:.2f}, lexical_overlap={overlap:.2f} < {overlap_threshold})."
    )
    return GuardrailResult(True, reason, "grounding")
