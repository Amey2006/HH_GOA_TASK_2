"""
main.py
-------
FastAPI entrypoint. Run with:

    uvicorn backend.main:app --host 0.0.0.0 --port 8000

Everything expensive (embedding model, FAISS index+metadata) is loaded ONCE
at startup into module-level / app.state singletons and kept resident in RAM
for the life of the process -- that's the "load embeddings in RAM, search with
FAISS on CPU" half of the latency strategy actually being implemented, not
just described.
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow `backend.*` imports when run directly

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.embeddings import EmbeddingModel
from backend.vector_store import VectorStore
from backend.stt import SarvamSTT
from backend.translate import SarvamTranslate
from backend.llm import GroqLLM
from backend.latency import LatencyStore
from backend.pipeline import RAGHarness
from backend.schemas import (
    TextQueryRequest, QueryResponse, LatencyStatsResponse, LatencyPercentiles, HealthResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("voice-rag")

app = FastAPI(title="HH Goa 2026 - Voice RAG", version="1.0.0")

if settings.cors_allow_all:
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )

_state = {"harness": None, "vector_store": None, "embedding_model": None}


def _validate_groq_models(llm: GroqLLM):
    """
    Confirms the configured primary/fallback model IDs actually exist for
    this Groq API key, at boot, and logs a loud, specific warning if not --
    Groq deprecates/renames free-tier models with short notice, and a bad
    model ID otherwise only surfaces as a mysterious "answer refused" on the
    grounding guardrail deep inside a real user request. See scripts/check_setup.py
    for a standalone version of this same check you can run before starting the server.
    """
    try:
        available = {m.id for m in llm.client.models.list().data}
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not fetch Groq's model list to validate config (%s). Skipping this check.", e)
        return
    for label, model_id in (("GROQ_PRIMARY_MODEL", llm.primary_model), ("GROQ_FALLBACK_MODEL", llm.fallback_model)):
        if model_id not in available:
            logger.warning(
                "'%s=%s' is NOT in your Groq account's available models -- every answer will fail "
                "and fall back to a refusal message until this is fixed. Available models: %s",
                label, model_id, ", ".join(sorted(available)),
            )


@app.on_event("startup")
def load_everything():
    logger.info("Loading embedding model: %s", settings.embedding_model_name)
    embedding_model = EmbeddingModel(settings.embedding_model_name, device="cpu")
    logger.info("Warming up embedding model...")
    warmup_start = time.perf_counter()
    embedding_model.warmup()
    logger.info("Warmup done in %.1fms.", (time.perf_counter() - warmup_start) * 1000)
    _state["embedding_model"] = embedding_model

    vector_store = None
    index_path = settings.index_dir
    if (index_path / "index.faiss").exists():
        logger.info("Loading FAISS index from %s", index_path)
        vector_store = VectorStore.load(str(index_path), ef_search=settings.hnsw_ef_search)
        logger.info("Loaded %d chunks into RAM.", len(vector_store.metadata))
    else:
        logger.warning(
            "No FAISS index found at %s. Run scripts/build_index.py first. "
            "The API will start but /api/query/* will return a helpful error.",
            index_path,
        )
    _state["vector_store"] = vector_store

    stt = SarvamSTT(settings.sarvam_api_key, settings.sarvam_stt_model, settings.max_retries,
                     settings.retry_backoff_seconds) if settings.sarvam_api_key else None
    translator = SarvamTranslate(settings.sarvam_api_key, settings.sarvam_translate_model,
                                  settings.max_retries, settings.retry_backoff_seconds) if settings.sarvam_api_key else None
    if not settings.sarvam_api_key:
        logger.warning("SARVAM_API_KEY not set -- voice input and translation will be disabled.")

    llm = GroqLLM(
        settings.groq_api_key, settings.groq_primary_model, settings.groq_fallback_model,
        settings.groq_max_tokens, settings.groq_temperature, settings.max_retries, settings.retry_backoff_seconds,
    )
    if not settings.groq_api_key:
        logger.warning("GROQ_API_KEY not set -- answer generation will fail until it is.")
    else:
        _validate_groq_models(llm)

    latency_store = LatencyStore(maxlen=settings.latency_log_size)

    if vector_store is not None:
        harness = RAGHarness(
            embedding_model=embedding_model, vector_store=vector_store, stt=stt, translator=translator, llm=llm,
            latency_store=latency_store, top_k=settings.top_k, top_k_for_llm=settings.top_k_for_llm,
            off_topic_threshold=settings.off_topic_similarity_threshold,
            grounding_overlap_threshold=settings.grounding_overlap_threshold,
        )
    else:
        harness = None

    _state["harness"] = harness
    _state["latency_store"] = latency_store
    logger.info("Startup complete.")


def _get_harness() -> RAGHarness:
    harness = _state.get("harness")
    if harness is None:
        raise HTTPException(
            status_code=503,
            detail="Index not loaded. Run `python scripts/build_index.py` first, then restart the server.",
        )
    return harness


@app.get("/api/health", response_model=HealthResponse)
def health():
    vs = _state.get("vector_store")
    em = _state.get("embedding_model")
    return HealthResponse(
        status="ok",
        index_loaded=vs is not None,
        total_chunks=len(vs.metadata) if vs is not None else 0,
        embedding_model=em.model_name if em is not None else "",
    )


@app.post("/api/query/text", response_model=QueryResponse)
def query_text(req: TextQueryRequest):
    harness = _get_harness()
    return harness.run_text_query(req.text, source_lang=req.source_lang or "auto")


@app.post("/api/query/voice", response_model=QueryResponse)
async def query_voice(audio: UploadFile = File(...), source_lang: str = Form("auto")):
    harness = _get_harness()
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")
    return harness.run_voice_query(audio_bytes, filename=audio.filename or "audio.wav")


@app.get("/api/latency/stats", response_model=LatencyStatsResponse)
def latency_stats():
    store: LatencyStore = _state.get("latency_store")
    if store is None:
        return LatencyStatsResponse()
    stats = store.stats()
    return LatencyStatsResponse(
        retrieval_pipeline=LatencyPercentiles(**stats["retrieval_pipeline"]) if stats["retrieval_pipeline"] else None,
        end_to_end=LatencyPercentiles(**stats["end_to_end"]) if stats["end_to_end"] else None,
    )


# Serve the frontend last, so it doesn't shadow the /api/* routes above.
if settings.frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(settings.frontend_dir), html=True), name="frontend")
