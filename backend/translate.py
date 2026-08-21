"""
translate.py
------------
Sarvam text translation (Mayura model), used two ways in the pipeline:

  1. INBOUND:  a typed (non-voice) query in an Indic script -> English,
               before embedding, so it matches the English corpus.
  2. OUTBOUND: the final grounded English answer -> the user's own detected
               language, so the response comes back "in the way the user asked",
               per the plan.

Both directions reuse the same client/method with source/target swapped.
Mayura caps input at 1000 chars -- fine for queries and short answers; if a
future model/endpoint change lowers that limit, the API call will fail
gracefully and the pipeline falls back to returning English (see pipeline.py).
"""
from dataclasses import dataclass
from typing import Optional

from backend.retry import retry_call


@dataclass
class TranslationResult:
    text: str
    ok: bool
    error: Optional[str] = None


class SarvamTranslate:
    def __init__(self, api_key: str, model: str = "mayura:v1", max_retries: int = 2, backoff: float = 0.4):
        from sarvamai import SarvamAI

        self.client = SarvamAI(api_subscription_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.backoff = backoff

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        if not text.strip():
            return TranslationResult(text="", ok=True)
        if source_lang == target_lang:
            return TranslationResult(text=text, ok=True)

        def _call():
            return self.client.text.translate(
                input=text[:1000],
                source_language_code=source_lang,
                target_language_code=target_lang,
                model=self.model,
            )

        try:
            response = retry_call(_call, max_retries=self.max_retries, backoff_seconds=self.backoff)
            translated = getattr(response, "translated_text", "") or ""
            return TranslationResult(text=translated.strip(), ok=True)
        except Exception as e:  # noqa: BLE001
            return TranslationResult(text=text, ok=False, error=str(e))
