"""
config.py
---------
All tunables live here and are read from environment variables (see .env.example
at the repo root). Nothing else in the codebase should call os.environ directly --
that keeps every setting discoverable in one place.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # repo root

# .env is never loaded automatically -- python-dotenv only reads it if we
# explicitly tell it to. Load it here, using an absolute path, so it works
# no matter what directory you run `uvicorn` / a script from.
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv  

load_dotenv(BASE_DIR / ".env")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y"}


@dataclass
class Settings:
    # ---- API keys (required at runtime, never hardcode these) -----------
    sarvam_api_key: str = field(default_factory=lambda: os.environ.get("SARVAM_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: os.environ.get("GROQ_API_KEY", ""))

    # ---- Embedding model ---------------------------------------------
    # Small + fast + CPU-friendly. Swap for BAAI/bge-small-en-v1.5 if you want
    # a little more retrieval quality at a small latency cost.
    embedding_model_name: str = field(
        default_factory=lambda: os.environ.get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 384))

    # ---- Groq LLM -------------------------------------------------------
    # llama-3.1-8b-instant / llama-3.3-70b-versatile were deprecated by Groq
    # in June 2026. These are Groq's own recommended, free-tier replacements.
    # Check https://console.groq.com/docs/models before every submission --
    # Groq retires free models with only a few weeks' notice.
    groq_primary_model: str = field(
        default_factory=lambda: os.environ.get("GROQ_PRIMARY_MODEL", "openai/gpt-oss-20b")
    )
    groq_fallback_model: str = field(
        default_factory=lambda: os.environ.get("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
    )
    groq_max_tokens: int = field(default_factory=lambda: _env_int("GROQ_MAX_TOKENS", 300))
    groq_temperature: float = field(default_factory=lambda: _env_float("GROQ_TEMPERATURE", 0.2))

    # ---- Sarvam models ----------------------------------------------
    sarvam_stt_model: str = field(default_factory=lambda: os.environ.get("SARVAM_STT_MODEL", "saaras:v3"))
    sarvam_translate_model: str = field(
        default_factory=lambda: os.environ.get("SARVAM_TRANSLATE_MODEL", "mayura:v1")
    )

    # ---- Retrieval --------------------------------------------------
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 8))
    top_k_for_llm: int = field(default_factory=lambda: _env_int("TOP_K_FOR_LLM", 3))
    hnsw_m: int = field(default_factory=lambda: _env_int("HNSW_M", 32))
    hnsw_ef_construction: int = field(default_factory=lambda: _env_int("HNSW_EF_CONSTRUCTION", 200))
    hnsw_ef_search: int = field(default_factory=lambda: _env_int("HNSW_EF_SEARCH", 32))

    # Below this cosine similarity, we treat the query as "no relevant
    # passage found" -> off-topic guardrail fires and we never call the LLM.
    off_topic_similarity_threshold: float = field(
        default_factory=lambda: _env_float("OFF_TOPIC_SIMILARITY_THRESHOLD", 0.32)
    )
    # Minimum lexical-overlap ratio between the answer and the retrieved
    # context for the grounding guardrail to accept the answer.
    grounding_overlap_threshold: float = field(
        default_factory=lambda: _env_float("GROUNDING_OVERLAP_THRESHOLD", 0.12)
    )

    # ---- Chunking (offline index build) ------------------------------
    chunk_strategy: str = field(default_factory=lambda: os.environ.get("CHUNK_STRATEGY", "auto"))
    fixed_chunk_size: int = field(default_factory=lambda: _env_int("FIXED_CHUNK_SIZE", 400))
    fixed_chunk_overlap: int = field(default_factory=lambda: _env_int("FIXED_CHUNK_OVERLAP", 80))
    sentence_window_size: int = field(default_factory=lambda: _env_int("SENTENCE_WINDOW_SIZE", 3))
    sentence_window_overlap: int = field(default_factory=lambda: _env_int("SENTENCE_WINDOW_OVERLAP", 1))
    semantic_similarity_threshold: float = field(
        default_factory=lambda: _env_float("SEMANTIC_SIMILARITY_THRESHOLD", 0.55)
    )
    passage_level_char_limit: int = field(default_factory=lambda: _env_int("PASSAGE_LEVEL_CHAR_LIMIT", 600))
    semantic_trigger_char_limit: int = field(
        default_factory=lambda: _env_int("SEMANTIC_TRIGGER_CHAR_LIMIT", 1200)
    )

    # ---- Retries -------------------------------------------------------
    # Kept small on purpose: retries only ever fire for genuinely transient
    # errors now (see backend/llm.py) -- a bad model ID or bad API key fails
    # in one attempt instead of burning multiple retries x multiple models
    # worth of backoff on something retrying can't fix.
    max_retries: int = field(default_factory=lambda: _env_int("MAX_RETRIES", 1))
    retry_backoff_seconds: float = field(default_factory=lambda: _env_float("RETRY_BACKOFF_SECONDS", 0.3))

    # ---- Paths -----------------------------------------------------
    data_dir: Path = BASE_DIR / "data"
    index_dir: Path = BASE_DIR / "backend" / "index"
    results_dir: Path = BASE_DIR / "results"
    frontend_dir: Path = BASE_DIR / "frontend"

    # ---- Misc ------------------------------------------------------
    latency_log_size: int = field(default_factory=lambda: _env_int("LATENCY_LOG_SIZE", 2000))
    cors_allow_all: bool = field(default_factory=lambda: _env_bool("CORS_ALLOW_ALL", True))


settings = Settings()
