"""
stt.py
------
Speech-to-text via Sarvam's Saaras v3 model.

We use mode="translate", which sends Indic (or English) speech straight to
English text in a single API call -- this is exactly the "convert query
fastly into English" step from the plan, done as part of transcription
instead of as a second network round-trip.

Sarvam also returns `language_code` (BCP-47, e.g. "hi-IN") so we know what
language to translate the final answer back into for the user.
"""
import io
from dataclasses import dataclass
from typing import Optional

from backend.retry import retry_call


@dataclass
class TranscriptionResult:
    transcript_en: str
    detected_language: str  # BCP-47, e.g. "hi-IN"; "en-IN" if already English
    ok: bool
    error: Optional[str] = None


class SarvamSTT:
    def __init__(self, api_key: str, model: str = "saaras:v3", max_retries: int = 2, backoff: float = 0.4):
        from sarvamai import SarvamAI

        self.client = SarvamAI(api_subscription_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.backoff = backoff

    def transcribe_and_translate(self, audio_bytes: bytes, filename: str = "audio.wav") -> TranscriptionResult:
        def _call():
            buf = io.BytesIO(audio_bytes)
            buf.name = filename  # SDK reads .name to infer content-type in some versions
            return self.client.speech_to_text.transcribe(
                file=buf,
                model=self.model,
                mode="translate",  # -> English output regardless of spoken language
            )

        try:
            response = retry_call(_call, max_retries=self.max_retries, backoff_seconds=self.backoff)
            transcript = getattr(response, "transcript", "") or ""
            lang = getattr(response, "language_code", None) or "en-IN"
            return TranscriptionResult(transcript_en=transcript.strip(), detected_language=lang, ok=True)
        except Exception as e:  # noqa: BLE001
            return TranscriptionResult(
                transcript_en="", detected_language="en-IN", ok=False, error=str(e)
            )
