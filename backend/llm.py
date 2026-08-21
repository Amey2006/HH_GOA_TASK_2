"""
llm.py
------
Answer generation via Groq (free, extremely fast inference). The model is
forced into JSON mode and asked to self-report whether its own answer is
grounded in the supplied context -- that self-report becomes one of the two
signals the grounding guardrail checks (see guardrails.check_grounding).

Reliability features (the "harness" requirements):
  - retries with backoff on transient failures
  - automatic fallback to a second model if the primary is unavailable/erroring
  - a single JSON-repair retry if the model returns malformed JSON
  - every failure path returns a structured, ungrounded-by-default result
    instead of raising -- the pipeline always gets something safe to guardrail
"""
import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from backend.retry import retry_call

logger = logging.getLogger("voice-rag.llm")

SYSTEM_PROMPT = """You are a careful retrieval-grounded assistant for a Hack the Hills Goa 2026 RAG demo.
You will be given a user question and a set of retrieved passages (numbered [1], [2], ...).

Rules:
- Answer ONLY using information present in the passages. Do not use outside knowledge.
- If the passages do not contain enough information to answer, say so honestly instead of guessing.
- Keep the answer short and direct (2-4 sentences) unless the question clearly needs more.
- Respond in {target_language} if you can do so accurately; otherwise respond in English.
- You MUST respond with a single JSON object and nothing else, in this exact shape:
{{"answer": "<your answer text>", "grounded": <true or false>, "confidence": <0.0-1.0>, "used_sources": [<int indices you actually used>]}}
"""

USER_PROMPT_TEMPLATE = """Question: {question}

Passages:
{passages}

Respond with the JSON object only."""


@dataclass
class LLMResult:
    answer: str
    grounded: bool
    confidence: float
    used_sources: List[int] = field(default_factory=list)
    ok: bool = True
    model_used: Optional[str] = None
    error: Optional[str] = None


def _extract_json(raw: str) -> dict:
    raw = raw.strip()
    # Strip markdown code fences if the model added them despite instructions.
    raw = re.sub(r"^```(json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    return json.loads(raw)


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        primary_model: str,
        fallback_model: str,
        max_tokens: int = 400,
        temperature: float = 0.2,
        max_retries: int = 2,
        backoff: float = 0.4,
    ):
        import groq
        from groq import Groq

        self.client = Groq(api_key=api_key)
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.backoff = backoff

        # Only retry errors that are actually transient (network blips, Groq's
        # side being briefly overloaded, rate limiting). A 400/401/403/404/422
        # means the request itself is wrong -- e.g. the configured model ID
        # doesn't exist for this API key -- and retrying it will just fail the
        # same way every time while burning several seconds of latency. Those
        # fail immediately instead, so generate() can move on to the fallback
        # model right away.
        self._transient_errors = (
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.RateLimitError,
            groq.InternalServerError,
        )

    def _call_model(self, model: str, question: str, passages: List[str], target_language: str) -> str:
        numbered = "\n".join(f"[{i+1}] {p}" for i, p in enumerate(passages))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT.format(target_language=target_language)},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(question=question, passages=numbered)},
        ]

        def _call():
            return self.client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                response_format={"type": "json_object"},
            )

        completion = retry_call(
            _call, max_retries=self.max_retries, backoff_seconds=self.backoff,
            retry_on=self._transient_errors,
        )
        return completion.choices[0].message.content

    def generate(self, question: str, passages: List[str], target_language: str = "English") -> LLMResult:
        if not passages:
            return LLMResult(
                answer="I don't have any relevant passages to answer this from.",
                grounded=False,
                confidence=0.0,
                ok=True,
            )

        last_error = None
        config_error = False  # true if the failure looks like a bad model ID / bad key, not a blip

        for model in (self.primary_model, self.fallback_model):
            try:
                raw = self._call_model(model, question, passages, target_language)
                try:
                    parsed = _extract_json(raw)
                except json.JSONDecodeError:
                    # one repair attempt: ask the same model to fix its own output
                    repair_raw = self._call_model(
                        model,
                        question=f"Your previous reply was not valid JSON: {raw}\n\nRe-answer this question, "
                        f"remembering to output ONLY the JSON object: {question}",
                        passages=passages,
                        target_language=target_language,
                    )
                    parsed = _extract_json(repair_raw)

                return LLMResult(
                    answer=str(parsed.get("answer", "")).strip(),
                    grounded=bool(parsed.get("grounded", False)),
                    confidence=float(parsed.get("confidence", 0.0) or 0.0),
                    used_sources=list(parsed.get("used_sources", []) or []),
                    ok=True,
                    model_used=model,
                )
            except Exception as e:  # noqa: BLE001 - try next model in the fallback chain
                last_error = f"[{model}] {e}"
                logger.warning("Groq call failed for model=%s: %s", model, e)
                status = getattr(e, "status_code", None)
                if status in (400, 401, 403, 404, 422):
                    config_error = True
                continue

        if config_error:
            answer = (
                "The LLM is misconfigured on the server (the configured Groq model isn't available "
                "for this API key). Run `python scripts/check_setup.py` to see exactly which models "
                "your key can use, then update GROQ_PRIMARY_MODEL / GROQ_FALLBACK_MODEL in .env."
            )
        else:
            answer = "The answer-generation service is temporarily unavailable. Please try again."

        return LLMResult(answer=answer, grounded=False, confidence=0.0, ok=False, error=last_error)
