"""
schemas.py
----------
Pydantic models for every request/response the API exchanges. Keeping these
explicit (rather than passing raw dicts around) is what "structured input/output
handling" in the harness requirement actually means in practice: every stage of
the pipeline passes typed, validated objects to the next stage.
"""
from typing import List, Optional
from pydantic import BaseModel, Field


class SourceChunk(BaseModel):
    chunk_id: int
    text: str
    score: float
    strategy: str
    query_type: Optional[str] = None
    is_selected: Optional[bool] = None


class PipelineStage(BaseModel):
    name: str
    ms: float
    ok: bool
    detail: Optional[str] = None


class GuardrailInfo(BaseModel):
    triggered: bool = False
    reason: Optional[str] = None
    stage: Optional[str] = None  # "input" | "off_topic" | "grounding"


class QueryResponse(BaseModel):
    request_id: str
    transcript: str                      # what the user asked, in original language
    transcript_en: str                   # English version used for retrieval
    detected_language: str               # BCP-47 code, e.g. "hi-IN"
    answer: str                          # final answer, translated back to user's language
    answer_en: str                       # English answer (used for grounding checks)
    grounded: bool
    confidence: float
    sources: List[SourceChunk] = Field(default_factory=list)
    guardrail: GuardrailInfo = Field(default_factory=GuardrailInfo)
    stages: List[PipelineStage] = Field(default_factory=list)
    retrieval_pipeline_ms: float
    end_to_end_ms: float


class TextQueryRequest(BaseModel):
    text: str
    source_lang: Optional[str] = "auto"  # BCP-47 code or "auto"


class LatencyPercentiles(BaseModel):
    p50: float
    p70: float
    p100: float
    n: int


class LatencyStatsResponse(BaseModel):
    retrieval_pipeline: Optional[LatencyPercentiles] = None
    end_to_end: Optional[LatencyPercentiles] = None
    target_ms: float = 200.0


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_chunks: int
    embedding_model: str
