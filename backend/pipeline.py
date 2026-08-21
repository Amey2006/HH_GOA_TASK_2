"""
pipeline.py
-----------
This is the "harness" the task asks for: a structured orchestrator, not a
single prompt-in/text-out call. RAGHarness.run_voice_query / run_text_query
walk a fixed sequence of typed stages, each one timed, each one guarded, each
one able to fail without crashing the request:

  voice: [input guardrail] -> STT+translate(Sarvam) -> [retrieval pipeline] -> LLM(Groq) -> [grounding guardrail] -> localize answer
  text:  [input guardrail] -> translate-to-English(Sarvam, if needed)      -> [retrieval pipeline] -> LLM(Groq) -> [grounding guardrail] -> localize answer

  "[retrieval pipeline]" = embed query (CPU) -> FAISS search (CPU, in-RAM) -> [off-topic guardrail]

Every external call (Sarvam, Groq) already retries internally (see stt.py /
translate.py / llm.py); this module is responsible for what happens when they
still fail: never raise to the caller, always return a QueryResponse with an
honest message and guardrail info set.
"""
import time
import uuid
from typing import List, Optional

from backend.embeddings import EmbeddingModel
from backend.vector_store import VectorStore
from backend.stt import SarvamSTT
from backend.translate import SarvamTranslate
from backend.llm import GroqLLM
from backend.latency import Stage, StageTiming, LatencyStore
from backend import guardrails
from backend.schemas import QueryResponse, SourceChunk, GuardrailInfo, PipelineStage

LANGUAGE_NAMES = {
    "en-IN": "English", "en": "English",
    "hi-IN": "Hindi", "hi": "Hindi",
    "bn-IN": "Bengali", "bn": "Bengali",
    "kn-IN": "Kannada", "kn": "Kannada",
    "ml-IN": "Malayalam", "ml": "Malayalam",
    "mr-IN": "Marathi", "mr": "Marathi",
    "od-IN": "Odia", "or-IN": "Odia", "or": "Odia",
    "pa-IN": "Punjabi", "pa": "Punjabi",
    "ta-IN": "Tamil", "ta": "Tamil",
    "te-IN": "Telugu", "te": "Telugu",
    "gu-IN": "Gujarati", "gu": "Gujarati",
    "ur-IN": "Urdu", "ur": "Urdu",
}


def _lang_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, "English")


class RAGHarness:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
        stt: Optional[SarvamSTT],
        translator: Optional[SarvamTranslate],
        llm: GroqLLM,
        latency_store: LatencyStore,
        top_k: int = 8,
        top_k_for_llm: int = 4,
        off_topic_threshold: float = 0.32,
        grounding_overlap_threshold: float = 0.12,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.stt = stt
        self.translator = translator
        self.llm = llm
        self.latency_store = latency_store
        self.top_k = top_k
        self.top_k_for_llm = top_k_for_llm
        self.off_topic_threshold = off_topic_threshold
        self.grounding_overlap_threshold = grounding_overlap_threshold

    # ------------------------------------------------------------------ #
    # Public entry points
    # ------------------------------------------------------------------ #
    def run_voice_query(self, audio_bytes: bytes, filename: str = "audio.wav") -> QueryResponse:
        stages: List[StageTiming] = []
        t_start = time.perf_counter()

        if self.stt is None:
            return self._error_response(
                "SARVAM_API_KEY is not configured on the server.", stages, t_start
            )

        with Stage("speech_to_text", stages) as s:
            stt_result = self.stt.transcribe_and_translate(audio_bytes, filename)
            if not stt_result.ok:
                s.ok, s.detail = False, stt_result.error

        if not stt_result.ok:
            return self._error_response(
                "Could not transcribe the audio. Please try again.", stages, t_start,
                original_text="",
            )

        return self._run_from_english(
            query_en=stt_result.transcript_en,
            original_text=stt_result.transcript_en,  # original == English; Sarvam did translate already
            detected_language=stt_result.detected_language,
            stages=stages,
            t_start=t_start,
        )

    def run_text_query(self, text: str, source_lang: str = "auto") -> QueryResponse:
        stages: List[StageTiming] = []
        t_start = time.perf_counter()

        with Stage("input_guardrail_prefilter", stages) as s:
            gr = guardrails.check_input(text)
            if gr.triggered:
                s.ok, s.detail = False, gr.reason

        if gr.triggered:
            return self._guardrail_response(text, text, "en-IN", gr, stages, t_start)

        detected_language = source_lang
        query_en = text

        needs_translation = source_lang != "en-IN" and source_lang != "en"
        if needs_translation and self.translator is not None:
            with Stage("translate_to_english", stages) as s:
                result = self.translator.translate(text, source_lang=source_lang, target_lang="en-IN")
                if not result.ok:
                    s.ok, s.detail = False, result.error
                query_en = result.text
                # If we asked for auto-detect, Sarvam can't tell us the code back through
                # this simplified wrapper, so we conservatively keep the caller's hint.
                detected_language = source_lang if source_lang != "auto" else "en-IN"
        elif source_lang in ("en-IN", "en"):
            detected_language = "en-IN"

        return self._run_from_english(
            query_en=query_en,
            original_text=text,
            detected_language=detected_language,
            stages=stages,
            t_start=t_start,
        )

    # ------------------------------------------------------------------ #
    # Shared core (both entry points converge here once we have English text)
    # ------------------------------------------------------------------ #
    def _run_from_english(
        self,
        query_en: str,
        original_text: str,
        detected_language: str,
        stages: List[StageTiming],
        t_start: float,
    ) -> QueryResponse:
        with Stage("input_guardrail", stages) as s:
            gr = guardrails.check_input(query_en)
            if gr.triggered:
                s.ok, s.detail = False, gr.reason
        if gr.triggered:
            return self._guardrail_response(original_text, query_en, detected_language, gr, stages, t_start)

        # ---------------- retrieval pipeline (the <200ms target) ---------------- #
        retrieval_start = time.perf_counter()

        with Stage("embed_query", stages):
            query_vec = self.embedding_model.encode_one(query_en)

        with Stage("faiss_search", stages):
            results = self.vector_store.search(query_vec, k=self.top_k)

        top_score = results[0][0] if results else 0.0
        with Stage("off_topic_guardrail", stages) as s:
            gr = guardrails.check_off_topic(top_score, self.off_topic_threshold)
            if gr.triggered:
                s.ok, s.detail = False, gr.reason

        retrieval_pipeline_ms = (time.perf_counter() - retrieval_start) * 1000

        sources = [
            SourceChunk(
                chunk_id=meta.chunk_id, text=meta.text, score=round(score, 4),
                strategy=meta.strategy, query_type=meta.query_type, is_selected=meta.is_selected,
            )
            for score, meta in results
        ]

        if gr.triggered:
            return self._guardrail_response(
                original_text, query_en, detected_language, gr, stages, t_start,
                retrieval_pipeline_ms=retrieval_pipeline_ms, sources=sources,
            )

        # ---------------- generation ---------------- #
        context_texts = [s.text for s in sources[: self.top_k_for_llm]]
        target_language_name = _lang_name(detected_language)

        with Stage("llm_generate", stages) as s:
            llm_result = self.llm.generate(query_en, context_texts, target_language=target_language_name)
            if not llm_result.ok:
                s.ok, s.detail = False, llm_result.error

        if not llm_result.ok:
            # The LLM call itself failed (bad model config, network, quota, etc.) --
            # this is a system error, not "the answer wasn't grounded", so it must
            # NOT be run through the grounding guardrail (which would silently
            # replace this diagnostic message with the generic refusal text and
            # hide exactly what went wrong).
            return self._guardrail_response(
                original_text, query_en, detected_language,
                guardrails.GuardrailResult(True, llm_result.answer, "llm_error"),
                stages, t_start, retrieval_pipeline_ms=retrieval_pipeline_ms, sources=sources,
            )

        joined_context = " ".join(context_texts)
        with Stage("grounding_guardrail", stages) as s:
            gr = guardrails.check_grounding(
                llm_result.answer, joined_context, llm_result.grounded, llm_result.confidence,
                self.grounding_overlap_threshold,
            )
            if gr.triggered:
                s.ok, s.detail = False, gr.reason

        answer_en = llm_result.answer
        if gr.triggered:
            answer_en = (
                "I don't have enough grounded information in the retrieved passages to "
                "answer that confidently, so I'd rather not guess."
            )

        # ---------------- localize answer back to the user's language ---------------- #
        final_answer = answer_en
        if detected_language not in ("en-IN", "en") and self.translator is not None:
            with Stage("translate_answer", stages) as s:
                result = self.translator.translate(answer_en, source_lang="en-IN", target_lang=detected_language)
                if not result.ok:
                    s.ok, s.detail = False, result.error
                final_answer = result.text if result.ok else answer_en

        end_to_end_ms = (time.perf_counter() - t_start) * 1000
        self.latency_store.record(retrieval_pipeline_ms, end_to_end_ms)

        return QueryResponse(
            request_id=str(uuid.uuid4()),
            transcript=original_text,
            transcript_en=query_en,
            detected_language=detected_language,
            answer=final_answer,
            answer_en=answer_en,
            grounded=not gr.triggered,
            confidence=llm_result.confidence,
            sources=sources,
            guardrail=GuardrailInfo(
                triggered=gr.triggered, reason=gr.reason, stage=gr.stage
            ) if gr.triggered else GuardrailInfo(),
            stages=[PipelineStage(name=st.name, ms=st.ms, ok=st.ok, detail=st.detail) for st in stages],
            retrieval_pipeline_ms=round(retrieval_pipeline_ms, 2),
            end_to_end_ms=round(end_to_end_ms, 2),
        )

    # ------------------------------------------------------------------ #
    # Helpers for early-exit responses (guardrail tripped / hard error)
    # ------------------------------------------------------------------ #
    def _guardrail_response(
        self, original_text, query_en, detected_language, gr, stages, t_start,
        retrieval_pipeline_ms: float = 0.0, sources: Optional[List[SourceChunk]] = None,
    ) -> QueryResponse:
        end_to_end_ms = (time.perf_counter() - t_start) * 1000
        self.latency_store.record(retrieval_pipeline_ms, end_to_end_ms)
        return QueryResponse(
            request_id=str(uuid.uuid4()),
            transcript=original_text,
            transcript_en=query_en,
            detected_language=detected_language,
            answer=gr.reason or "I can't help with that.",
            answer_en=gr.reason or "I can't help with that.",
            grounded=False,
            confidence=0.0,
            sources=sources or [],
            guardrail=GuardrailInfo(triggered=True, reason=gr.reason, stage=gr.stage),
            stages=[PipelineStage(name=st.name, ms=st.ms, ok=st.ok, detail=st.detail) for st in stages],
            retrieval_pipeline_ms=round(retrieval_pipeline_ms, 2),
            end_to_end_ms=round(end_to_end_ms, 2),
        )

    def _error_response(self, message: str, stages, t_start, original_text: str = "") -> QueryResponse:
        end_to_end_ms = (time.perf_counter() - t_start) * 1000
        return QueryResponse(
            request_id=str(uuid.uuid4()),
            transcript=original_text,
            transcript_en="",
            detected_language="en-IN",
            answer=message,
            answer_en=message,
            grounded=False,
            confidence=0.0,
            sources=[],
            guardrail=GuardrailInfo(triggered=True, reason=message, stage="system_error"),
            stages=[PipelineStage(name=st.name, ms=st.ms, ok=st.ok, detail=st.detail) for st in stages],
            retrieval_pipeline_ms=0.0,
            end_to_end_ms=round(end_to_end_ms, 2),
        )
